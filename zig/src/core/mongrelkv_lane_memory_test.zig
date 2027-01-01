//! MongrelKV lane-host memory restore refusal and borrowed cache-entry pinning regressions.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const t = std.testing;

/// A request's tokens and its finished event's reason.
const Box = struct {
    mutex: std.Io.Mutex = .init,
    tokens: std.ArrayList(u32) = .empty,
    failed: bool = false,
    reason: ?api.Reason = null,
    memory_version: ?u64 = null,
    message: [160]u8 = @splat(0), // the finish's message, cut to fit
    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *@This() = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(t.io);
        defer b.mutex.unlock(t.io);
        switch (e.*) {
            .tokens => |got| b.tokens.appendSlice(t.allocator, got) catch {
                b.failed = true;
            },
            .finished => |f| {
                b.reason = f.reason;
                b.memory_version = f.stats.memory_version;
                const n = @min(f.message.len, b.message.len);
                @memcpy(b.message[0..n], f.message[0..n]);
            },
            else => {},
        }
    }
    fn wait(b: *@This()) !void {
        for (0..10_000) |_| { // 10 s
            b.mutex.lockUncancelable(t.io);
            const done = b.reason != null;
            const failed = b.failed;
            b.mutex.unlock(t.io);
            if (failed) return error.OutOfMemory;
            if (done) return;
            std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
        }
        return error.Timeout;
    }
    fn deinit(b: *@This()) void {
        b.tokens.deinit(t.allocator);
    }
};

const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6 };

test "mongrelkv: MemoryRestoreFailed via lone backend and lone driver dropFailed fails closed without unfold" {
    const gpa = t.allocator;
    const MkCtrl = struct {
        gpa: std.mem.Allocator,
        staged: u32 = 0,
        dropped: u32 = 0,
        fn of(ctx: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ctx));
        }
        fn stage(ctx: *anyopaque, page: *const api.mongrelkv.StagedPage) anyerror!api.MemorySnapHandle {
            const self = of(ctx);
            self.staged += 1;
            const kept = try self.gpa.create(std.ArrayList(u32));
            kept.* = .empty;
            for (0..page.n_tokens) |i| try kept.append(self.gpa, @intCast((i + 1) % lanes.fake.vocab));
            return .{ .saved = kept, .at = page.n_tokens };
        }
        fn drop(ctx: *anyopaque, saved: *anyopaque) void {
            const self = of(ctx);
            self.dropped += 1;
            const kept: *std.ArrayList(u32) = @ptrCast(@alignCast(saved));
            kept.deinit(self.gpa);
            self.gpa.destroy(kept);
        }
        fn controller(self: *@This()) api.MongrelKvController {
            return .{ .ctx = self, .arch = .gemma4, .stageAndBuild = stage, .dropSnap = drop };
        }
    };
    const MkUnrestorable = struct {
        var base: *const lanes.backend.Backend.VTable = undefined;
        var vt: lanes.backend.Backend.VTable = undefined;
        var attempts: u32 = 0;
        var fed_placeholders: bool = false;
        fn prefill(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            if (s.reuse.saved != null and attempts == 0) {
                attempts += 1;
                s.reuse_failed = true;
                try lanes.memory_restore.refuseFallback(s);
                s.reuse = .{};
            }
            if (s.prompt().len > 0 and s.prompt()[0] == 0) fed_placeholders = true;
            return base.prefill(ptr, s);
        }
        fn install(core: *lanes.Engine) void {
            attempts = 0;
            fed_placeholders = false;
            base = core.backend.vtable;
            vt = base.*;
            vt.prefill = prefill;
            core.backend.vtable = &vt;
        }
    };
    const staged: api.mongrelkv.StagedPage = .{
        .format = .mkkv,
        .payload = .{ .mkkv = .{ .n_tokens = 4, .is_sparse_global_only = true } },
        .n_tokens = 4,
        .is_sparse_global_only = true,
    };
    const mk_req: api.Request = .{
        .prompt = &prompt,
        .max_tokens = 12,
        .drafts = false,
        .mongrel_kv = &staged,
        .mongrel_kv_disable_cache_write = true,
    };

    // 1. End-to-end lone backend: prefill calls refuseFallback -> error.MemoryRestoreFailed -> dropFailed.
    {
        var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        defer cfg.deinit(gpa);
        var target: lanes.fake.Fake = .{ .gpa = gpa };
        defer target.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
        defer core.deinit();
        MkUnrestorable.install(&core);
        var mk_ctrl: MkCtrl = .{ .gpa = gpa };
        var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 2, .context_window = 256, .mongrel_kv_arch = .gemma4 });
        host.mem_ops.mongrel_kv = mk_ctrl.controller();
        try host.start();
        defer host.stop();
        var got: Box = .{};
        defer got.deinit();
        try host.engine().submit(1, &mk_req, .{ .ctx = &got, .event = Box.event });
        try got.wait();
        try t.expectEqual(api.Reason.failed, got.reason.?);
        try t.expectStringStartsWith(&got.message, "mongrel_kv:");
        try t.expectEqual(@as(usize, 0), got.tokens.items.len);
        try t.expect(!MkUnrestorable.fed_placeholders);
        try t.expectEqual(@as(u32, 1), mk_ctrl.staged);
        try t.expectEqual(@as(u32, 1), mk_ctrl.dropped);
    }

    // 2. Direct lone-driver path (lane_host_lone.zig:86): error.MemoryRestoreFailed -> dropFailed never unfolds.
    {
        const LoneFail = struct {
            fn run(_: *anyopaque, _: *lanes.Stream, _: api.LoneHooks) anyerror!bool {
                return error.MemoryRestoreFailed;
            }
        };
        var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        defer cfg.deinit(gpa);
        var target: lanes.fake.Fake = .{ .gpa = gpa };
        defer target.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
        defer core.deinit();
        var mk_ctrl: MkCtrl = .{ .gpa = gpa };
        var unused: u8 = 0;
        var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 2, .context_window = 256, .mongrel_kv_arch = .gemma4 });
        host.mem_ops.mongrel_kv = mk_ctrl.controller();
        host.lone = .{ .ctx = &unused, .run = LoneFail.run, .plain = true };
        defer {
            @import("lane_host_end.zig").closeAll(&host);
            host.stop();
        }
        var got: Box = .{};
        defer got.deinit();
        try host.engine().submit(2, &mk_req, .{ .ctx = &got, .event = Box.event });
        const job = switch (host.takeJob()) {
            .job => |j| j,
            else => return error.TestUnexpectedResult,
        };
        const began = host.setup(job) orelse return error.TestUnexpectedResult;
        try t.expect(@import("lane_host_lone.zig").run(&host, job, began, false));
        try t.expectEqual(api.Reason.failed, got.reason.?);
        try t.expectStringStartsWith(&got.message, "mongrel_kv:");
        try t.expectEqual(@as(usize, 0), got.tokens.items.len);
        try t.expectEqual(@as(usize, 0), host.queued.items.len);
        try t.expectEqual(@as(u32, 1), mk_ctrl.staged);
        try t.expectEqual(@as(u32, 1), mk_ctrl.dropped);
    }
}

test "mongrelkv: lending keeps borrowed cache entry pinned and lookAgain is a no-op" {
    const gpa = t.allocator;
    const pc = @import("prompt_cache.zig");
    const lane_stream = @import("lane_stream.zig");
    const Snaps = struct {
        f: *lanes.fake.Fake,
        fn of(ctx: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ctx));
        }
        fn bytes(_: *anyopaque, _: u32) u64 {
            return 1;
        }
        fn save(ctx: *anyopaque, owner: ?*anyopaque, at: u32) !pc.Saved {
            return of(ctx).f.save(@ptrCast(@alignCast(owner.?)), at);
        }
        fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) !void {
            return error.BackendRestores;
        }
        fn drop(ctx: *anyopaque, saved: pc.Saved) void {
            of(ctx).f.drop(saved);
        }
    };
    const MkCtrl = struct {
        gpa: std.mem.Allocator,
        fn of(ctx: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ctx));
        }
        fn stage(ctx: *anyopaque, page: *const api.mongrelkv.StagedPage) anyerror!api.MemorySnapHandle {
            const self = of(ctx);
            const kept = try self.gpa.create(std.ArrayList(u32));
            kept.* = .empty;
            for (0..page.n_tokens) |i| try kept.append(self.gpa, @intCast((i + 1) % lanes.fake.vocab));
            return .{ .saved = kept, .at = page.n_tokens };
        }
        fn drop(ctx: *anyopaque, saved: *anyopaque) void {
            const self = of(ctx);
            const kept: *std.ArrayList(u32) = @ptrCast(@alignCast(saved));
            kept.deinit(self.gpa);
            self.gpa.destroy(kept);
        }
        fn controller(self: *@This()) api.MongrelKvController {
            return .{ .ctx = self, .arch = .gemma4, .stageAndBuild = stage, .dropSnap = drop };
        }
    };
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 4 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var snaps: Snaps = .{ .f = &target };
    var store = pc.Store.init(gpa, .{ .ptr = &snaps, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .min_gap = 4, .min_prompt = 0 }, 1000);
    defer store.deinit();
    var mk_ctrl: MkCtrl = .{ .gpa = gpa };
    const staged: api.mongrelkv.StagedPage = .{
        .format = .mkkv,
        .payload = .{ .mkkv = .{ .n_tokens = 8, .is_sparse_global_only = false, .has_local_swa_layers = false } },
        .n_tokens = 8,
        .is_sparse_global_only = false,
    };
    const key = [_]u32{ 0x8000_00AA, 2, 3, 4, 5, 6, 7, 8, 3, 1, 4, 1, 5, 9, 2, 6 };
    const mk_req: api.Request = .{
        .prompt = &prompt,
        .cache_key = &key,
        .history_len = 12,
        .salted = true,
        .cache_salt = 0xAA,
        .max_tokens = 2,
        .drafts = false,
        .mongrel_kv = &staged,
        .mongrel_kv_disable_cache_write = false,
    };
    // Turn 1 populates the isolated salted prompt cache entry at position 12.
    {
        var h1 = LaneHost.init(gpa, t.io, &core, .{ .lanes = 1, .context_window = 256, .prompt_cache = true, .cache_salt = true, .mongrel_kv_arch = .gemma4 });
        h1.cache = &store;
        h1.mem_ops.mongrel_kv = mk_ctrl.controller();
        try h1.start();
        defer h1.stop();
        var box1: Box = .{};
        defer box1.deinit();
        try h1.engine().submit(10, &mk_req, .{ .ctx = &box1, .event = Box.event });
        try box1.wait();
        try t.expect(store.entries.items.len > 0);
    }
    // Turn 2 (at=12 > mk_span=8, ctx=18): checks no length double-count, pinned borrow, and lookAgain no-op.
    var h2 = LaneHost.init(gpa, t.io, &core, .{ .lanes = 1, .context_window = 18, .prompt_cache = true, .cache_salt = true, .mongrel_kv_arch = .gemma4 });
    h2.cache = &store;
    h2.mem_ops.mongrel_kv = mk_ctrl.controller();
    defer {
        @import("lane_host_end.zig").closeAll(&h2);
        h2.stop();
    }
    var box2: Box = .{};
    defer box2.deinit();
    try h2.engine().submit(11, &mk_req, .{ .ctx = &box2, .event = Box.event });
    try t.expect(h2.admitOne());
    const job = h2.filling.items[0];
    try t.expect(job.entry != null);
    try t.expect(job.lent == null);
    try t.expect(job.entry.?.borrowers > 0);
    const saved_before = job.stream.reuse.saved;
    const at_before = job.stream.reuse.at;
    try t.expect(saved_before != null);
    try t.expectEqual(@as(u32, 12), at_before);
    try t.expectEqual(@as(usize, 16), job.memory_prompt.len);
    lane_stream.lookAgain(&h2, job);
    try t.expect(job.stream.reuse.saved == saved_before);
    try t.expectEqual(at_before, job.stream.reuse.at);
}

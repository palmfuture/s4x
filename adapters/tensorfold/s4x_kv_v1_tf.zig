// S4X-KV v1 Zig CUDA Driver & C-ABI Adapter for TensorFold
// License: Apache-2.0
//
// Provides:
//   1. Idiomatic Zig CUDA Driver API bindings (`cuModuleGetFunction` + `cuLaunchKernel`)
//      for launching the unmangled `extern "C" __global__` PTX/CUBIN entrypoints:
//        - s4x_kv_v1_seal_page64_f16
//        - s4x_kv_v1_seal_page64_bf16
//        - s4x_kv_v1_paged_decode_f16
//        - s4x_kv_v1_paged_decode_bf16
//        - s4x_kv_v1_paged_decode_reduce_f16
//        - s4x_kv_v1_paged_decode_reduce_bf16
//   2. Optional C-ABI bindings (`libs4x_kv_v1_sm86.so`) for GQA-grouped host launchers.
//   3. Self-contained Zig unit tests using a mock recording CUDA driver (zero external deps).

const std = @import("std");

pub const PAGE_TOKENS: i32 = 64;
pub const DEFAULT_SINK: i32 = 4;
pub const DEFAULT_WINDOW: i32 = 128;

pub const SIGN_K64: u64 = 0x44a5a749a05fe493;
pub const SIGN_V64: u64 = 0x036df10c74a991e2;
pub const SIGN_V128_LO: u64 = 0x561361169951af8b;
pub const SIGN_V128_HI: u64 = 0xdac3b5633bc507e7;

pub const CUdeviceptr = u64;
pub const CUmodule = ?*anyopaque;
pub const CUfunction = ?*anyopaque;
pub const CUstream = ?*anyopaque;
pub const CUresult = i32;

pub const CUDA_SUCCESS: CUresult = 0;

pub const Dtype = enum(i32) {
    f16 = 0,
    bf16 = 1,
};

pub const Error = error{
    CudaDriverError,
    InvalidHeadDim,
    InvalidGqaRatio,
    InvalidArgument,
    MissingWorkspace,
};

pub inline fn rotVForDim(head_dim: i32) i32 {
    return if (@rem(head_dim, 128) == 0) 128 else 64;
}

pub inline fn kPageBytes(head_dim: i32) usize {
    return @intCast(36 * head_dim);
}

pub inline fn vPageBytes(head_dim: i32) usize {
    const rv = rotVForDim(head_dim);
    return @intCast(32 * head_dim + 128 * @divExact(head_dim, rv));
}

pub const PoolDevice = struct {
    k_q: CUdeviceptr,
    k_mu: CUdeviceptr,
    k_rms: CUdeviceptr,
    v_q: CUdeviceptr,
    v_rms: CUdeviceptr,
    num_pages: i32,
    num_kv_heads: i32,
    head_dim: i32,
    rot_v: i32,

    pub fn validate(self: PoolDevice) Error!void {
        if (self.k_q == 0 or self.k_mu == 0 or self.k_rms == 0 or self.v_q == 0 or self.v_rms == 0) {
            return Error.InvalidArgument;
        }
        if (self.num_pages <= 0 or self.num_kv_heads <= 0 or self.head_dim <= 0) {
            return Error.InvalidArgument;
        }
        if (self.head_dim != 64 and self.head_dim != 128 and self.head_dim != 256 and self.head_dim != 512) {
            return Error.InvalidHeadDim;
        }
        if (self.rot_v != rotVForDim(self.head_dim)) {
            return Error.InvalidArgument;
        }
    }
};

pub const SealParams = struct {
    k_in: CUdeviceptr,
    v_in: CUdeviceptr,
    page_ids: CUdeviceptr,
    num_seal_pages: i32,
    pool: PoolDevice,
    dtype: Dtype,
};

pub const DecodeParams = struct {
    q: CUdeviceptr,
    pool: PoolDevice,
    block_tables: CUdeviceptr,
    num_sealed_pages: CUdeviceptr,
    max_pages: i32,
    k_tail: CUdeviceptr = 0,
    v_tail: CUdeviceptr = 0,
    num_tail_tokens: CUdeviceptr = 0,
    max_tail: i32 = 0,
    batch_size: i32,
    num_q_heads: i32,
    sm_scale: f32,
    v_skip_unrot: i32 = 0,
    num_splits: i32 = 1,
    dtype: Dtype,
    out: CUdeviceptr,
    ws_ml: CUdeviceptr = 0,
    ws_o: CUdeviceptr = 0,
};

/// Minimal TensorFold-style CUDA Driver interface (matches libcuda.so cuModuleGetFunction / cuLaunchKernel).
pub const DriverVTable = struct {
    ctx: ?*anyopaque = null,
    moduleGetFunction: *const fn (ctx: ?*anyopaque, hfunc: *CUfunction, hmod: CUmodule, name: [*:0]const u8) CUresult,
    launchKernel: *const fn (
        ctx: ?*anyopaque,
        f: CUfunction,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        block_x: u32,
        block_y: u32,
        block_z: u32,
        shared_mem_bytes: u32,
        stream: CUstream,
        kernel_params: [*]?*anyopaque,
        extra: ?[*]?*anyopaque,
    ) CUresult,
};

pub const KernelSymbols = struct {
    pub const seal_f16: [:0]const u8 = "s4x_kv_v1_seal_page64_f16";
    pub const seal_bf16: [:0]const u8 = "s4x_kv_v1_seal_page64_bf16";
    pub const decode_f16: [:0]const u8 = "s4x_kv_v1_paged_decode_f16";
    pub const decode_bf16: [:0]const u8 = "s4x_kv_v1_paged_decode_bf16";
    pub const reduce_f16: [:0]const u8 = "s4x_kv_v1_paged_decode_reduce_f16";
    pub const reduce_bf16: [:0]const u8 = "s4x_kv_v1_paged_decode_reduce_bf16";
};

pub const S4XKVModule = struct {
    driver: DriverVTable,
    fn_seal_f16: CUfunction,
    fn_seal_bf16: CUfunction,
    fn_decode_f16: CUfunction,
    fn_decode_bf16: CUfunction,
    fn_reduce_f16: CUfunction,
    fn_reduce_bf16: CUfunction,

    pub fn load(driver: DriverVTable, module: CUmodule) Error!S4XKVModule {
        var self: S4XKVModule = .{
            .driver = driver,
            .fn_seal_f16 = null,
            .fn_seal_bf16 = null,
            .fn_decode_f16 = null,
            .fn_decode_bf16 = null,
            .fn_reduce_f16 = null,
            .fn_reduce_bf16 = null,
        };
        if (driver.moduleGetFunction(driver.ctx, &self.fn_seal_f16, module, KernelSymbols.seal_f16.ptr) != CUDA_SUCCESS)
            return Error.CudaDriverError;
        if (driver.moduleGetFunction(driver.ctx, &self.fn_seal_bf16, module, KernelSymbols.seal_bf16.ptr) != CUDA_SUCCESS)
            return Error.CudaDriverError;
        if (driver.moduleGetFunction(driver.ctx, &self.fn_decode_f16, module, KernelSymbols.decode_f16.ptr) != CUDA_SUCCESS)
            return Error.CudaDriverError;
        if (driver.moduleGetFunction(driver.ctx, &self.fn_decode_bf16, module, KernelSymbols.decode_bf16.ptr) != CUDA_SUCCESS)
            return Error.CudaDriverError;
        if (driver.moduleGetFunction(driver.ctx, &self.fn_reduce_f16, module, KernelSymbols.reduce_f16.ptr) != CUDA_SUCCESS)
            return Error.CudaDriverError;
        if (driver.moduleGetFunction(driver.ctx, &self.fn_reduce_bf16, module, KernelSymbols.reduce_bf16.ptr) != CUDA_SUCCESS)
            return Error.CudaDriverError;
        return self;
    }

    pub fn launchSealPage64(self: *const S4XKVModule, params: SealParams, stream: CUstream) Error!void {
        try params.pool.validate();
        if (params.num_seal_pages < 0) return Error.InvalidArgument;
        if (params.num_seal_pages == 0) return;
        if (params.k_in == 0 or params.v_in == 0 or params.page_ids == 0) return Error.InvalidArgument;

        var k_in = params.k_in;
        var v_in = params.v_in;
        var page_ids = params.page_ids;
        var num_seal_pages = params.num_seal_pages;
        var k_q = params.pool.k_q;
        var k_mu = params.pool.k_mu;
        var k_rms = params.pool.k_rms;
        var v_q = params.pool.v_q;
        var v_rms = params.pool.v_rms;
        var pool_num_pages = params.pool.num_pages;
        var num_kv_heads = params.pool.num_kv_heads;
        var head_dim = params.pool.head_dim;

        var args = [_]?*anyopaque{
            @ptrCast(&k_in),
            @ptrCast(&v_in),
            @ptrCast(&page_ids),
            @ptrCast(&num_seal_pages),
            @ptrCast(&k_q),
            @ptrCast(&k_mu),
            @ptrCast(&k_rms),
            @ptrCast(&v_q),
            @ptrCast(&v_rms),
            @ptrCast(&pool_num_pages),
            @ptrCast(&num_kv_heads),
            @ptrCast(&head_dim),
        };

        const n_k_blocks: u32 = @intCast(@divExact(head_dim, 32));
        const n_v_blocks: u32 = @intCast(16 * @divExact(head_dim, params.pool.rot_v));
        const grid_x: u32 = n_k_blocks + n_v_blocks;
        const grid_y: u32 = @intCast(num_seal_pages * num_kv_heads);

        const func = if (params.dtype == .f16) self.fn_seal_f16 else self.fn_seal_bf16;
        const rc = self.driver.launchKernel(
            self.driver.ctx,
            func,
            grid_x,
            grid_y,
            1,
            128,
            1,
            1,
            0,
            stream,
            &args,
            null,
        );
        if (rc != CUDA_SUCCESS) return Error.CudaDriverError;
    }

    pub fn launchPagedDecode(self: *const S4XKVModule, params: DecodeParams, stream: CUstream) Error!void {
        try params.pool.validate();
        if (params.q == 0 or params.out == 0) return Error.InvalidArgument;
        if (params.batch_size <= 0 or params.num_q_heads <= 0) return Error.InvalidArgument;
        if (@rem(params.num_q_heads, params.pool.num_kv_heads) != 0) return Error.InvalidGqaRatio;
        if (params.max_pages < 0 or (params.max_pages > 0 and (params.block_tables == 0 or params.num_sealed_pages == 0))) {
            return Error.InvalidArgument;
        }
        if (params.max_tail < 0 or (params.max_tail > 0 and (params.k_tail == 0 or params.v_tail == 0 or params.num_tail_tokens == 0))) {
            return Error.InvalidArgument;
        }
        if (params.v_skip_unrot != 0 and params.v_skip_unrot != 1) return Error.InvalidArgument;
        if (params.num_splits < 1 or params.num_splits > 64) return Error.InvalidArgument;
        if (params.num_splits > 1 and (params.ws_ml == 0 or params.ws_o == 0)) {
            return Error.MissingWorkspace;
        }

        var q = params.q;
        var k_q = params.pool.k_q;
        var k_mu = params.pool.k_mu;
        var k_rms = params.pool.k_rms;
        var v_q = params.pool.v_q;
        var v_rms = params.pool.v_rms;
        var pool_num_pages = params.pool.num_pages;
        var num_kv_heads = params.pool.num_kv_heads;
        var head_dim = params.pool.head_dim;
        var block_tables = params.block_tables;
        var num_sealed_pages = params.num_sealed_pages;
        var max_pages = params.max_pages;
        var k_tail = params.k_tail;
        var v_tail = params.v_tail;
        var num_tail_tokens = params.num_tail_tokens;
        var max_tail = params.max_tail;
        var batch_size = params.batch_size;
        var num_q_heads = params.num_q_heads;
        var sm_scale = params.sm_scale;
        var v_skip_unrot = params.v_skip_unrot;
        var num_splits = params.num_splits;
        var out = params.out;
        var ws_ml = params.ws_ml;
        var ws_o = params.ws_o;

        var args = [_]?*anyopaque{
            @ptrCast(&q),
            @ptrCast(&k_q),
            @ptrCast(&k_mu),
            @ptrCast(&k_rms),
            @ptrCast(&v_q),
            @ptrCast(&v_rms),
            @ptrCast(&pool_num_pages),
            @ptrCast(&num_kv_heads),
            @ptrCast(&head_dim),
            @ptrCast(&block_tables),
            @ptrCast(&num_sealed_pages),
            @ptrCast(&max_pages),
            @ptrCast(&k_tail),
            @ptrCast(&v_tail),
            @ptrCast(&num_tail_tokens),
            @ptrCast(&max_tail),
            @ptrCast(&batch_size),
            @ptrCast(&num_q_heads),
            @ptrCast(&sm_scale),
            @ptrCast(&v_skip_unrot),
            @ptrCast(&num_splits),
            @ptrCast(&out),
            @ptrCast(&ws_ml),
            @ptrCast(&ws_o),
        };

        const func = if (params.dtype == .f16) self.fn_decode_f16 else self.fn_decode_bf16;
        const rc = self.driver.launchKernel(
            self.driver.ctx,
            func,
            @intCast(num_splits),
            @intCast(num_q_heads),
            @intCast(batch_size),
            128,
            1,
            1,
            0,
            stream,
            &args,
            null,
        );
        if (rc != CUDA_SUCCESS) return Error.CudaDriverError;

        if (num_splits > 1) {
            var red_args = [_]?*anyopaque{
                @ptrCast(&ws_ml),
                @ptrCast(&ws_o),
                @ptrCast(&batch_size),
                @ptrCast(&num_q_heads),
                @ptrCast(&head_dim),
                @ptrCast(&num_splits),
                @ptrCast(&out),
            };
            const red_fn = if (params.dtype == .f16) self.fn_reduce_f16 else self.fn_reduce_bf16;
            const red_threads: u32 = if (head_dim <= 128) 128 else 256;
            const rc2 = self.driver.launchKernel(
                self.driver.ctx,
                red_fn,
                @intCast(batch_size * num_q_heads),
                1,
                1,
                red_threads,
                1,
                1,
                0,
                stream,
                &red_args,
                null,
            );
            if (rc2 != CUDA_SUCCESS) return Error.CudaDriverError;
        }
    }
};

/// Optional C-ABI bindings for linking directly against `libs4x_kv_v1_sm86.so`
/// (provides GQA-grouped host launchers + automatic Split-KV sizing).
pub const CPool = extern struct {
    k_q: ?*u8,
    k_mu: ?*u16,
    k_rms: ?*u16,
    v_q: ?*u8,
    v_rms: ?*u16,
    num_pages: i32,
    num_kv_heads: i32,
    head_dim: i32,
    rot_v: i32,
};

pub const cabi = struct {
    pub extern "c" fn s4x_kv_v1_sm86_seal_page64(
        k_in: ?*const anyopaque,
        v_in: ?*const anyopaque,
        page_ids: ?[*]const i32,
        num_seal_pages: i32,
        pool: *const CPool,
        dtype: i32,
        stream: CUstream,
    ) i32;

    pub extern "c" fn s4x_kv_v1_sm86_decode_num_splits(
        batch_size: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        max_pages: i32,
    ) i32;

    pub extern "c" fn s4x_kv_v1_sm86_decode_workspace_bytes(
        batch_size: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        max_pages: i32,
    ) usize;

    pub extern "c" fn s4x_kv_v1_sm86_paged_decode(
        q: ?*const anyopaque,
        pool: *const CPool,
        block_tables: ?[*]const i32,
        num_sealed_pages: ?[*]const i32,
        max_pages: i32,
        k_tail: ?*const anyopaque,
        v_tail: ?*const anyopaque,
        num_tail_tokens: ?[*]const i32,
        max_tail: i32,
        batch_size: i32,
        num_q_heads: i32,
        sm_scale: f32,
        v_skip_unrot: i32,
        dtype: i32,
        out: ?*anyopaque,
        workspace: ?*anyopaque,
        workspace_bytes: usize,
        stream: CUstream,
    ) i32;
};

// ============================================================================
// Self-Contained Unit Tests (Mock Recording CUDA Driver, Zero External Deps)
// ============================================================================

const MockLaunchRecord = struct {
    func_id: usize,
    grid: [3]u32,
    block: [3]u32,
};

const MockDriverState = struct {
    loaded_count: usize = 0,
    launches: [8]MockLaunchRecord = undefined,
    launch_count: usize = 0,

    fn getFunc(ctx: ?*anyopaque, hfunc: *CUfunction, _: CUmodule, name: [*:0]const u8) CUresult {
        const self: *MockDriverState = @ptrCast(@alignCast(ctx.?));
        const s = std.mem.span(name);
        const id: usize = if (std.mem.eql(u8, s, KernelSymbols.seal_f16))
            1
        else if (std.mem.eql(u8, s, KernelSymbols.seal_bf16))
            2
        else if (std.mem.eql(u8, s, KernelSymbols.decode_f16))
            3
        else if (std.mem.eql(u8, s, KernelSymbols.decode_bf16))
            4
        else if (std.mem.eql(u8, s, KernelSymbols.reduce_f16))
            5
        else if (std.mem.eql(u8, s, KernelSymbols.reduce_bf16))
            6
        else
            return 1;
        hfunc.* = @ptrFromInt(id);
        self.loaded_count += 1;
        return CUDA_SUCCESS;
    }

    fn launch(
        ctx: ?*anyopaque,
        f: CUfunction,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        _: u32,
        _: CUstream,
        _: [*]?*anyopaque,
        _: ?[*]?*anyopaque,
    ) CUresult {
        const self: *MockDriverState = @ptrCast(@alignCast(ctx.?));
        self.launches[self.launch_count] = .{
            .func_id = @intFromPtr(f.?),
            .grid = .{ gx, gy, gz },
            .block = .{ bx, by, bz },
        };
        self.launch_count += 1;
        return CUDA_SUCCESS;
    }

    fn vtable(self: *MockDriverState) DriverVTable {
        return .{
            .ctx = self,
            .moduleGetFunction = getFunc,
            .launchKernel = launch,
        };
    }
};

test "S4XKVModule loads symbols and dispatches seal + split-KV decode cleanly" {
    var mock = MockDriverState{};
    const mod = try S4XKVModule.load(mock.vtable(), null);
    try std.testing.expectEqual(@as(usize, 6), mock.loaded_count);
    try std.testing.expectEqual(@as(usize, 8832), kPageBytes(128) + vPageBytes(128));

    const pool = PoolDevice{
        .k_q = 0x1000,
        .k_mu = 0x2000,
        .k_rms = 0x3000,
        .v_q = 0x4000,
        .v_rms = 0x5000,
        .num_pages = 512,
        .num_kv_heads = 8,
        .head_dim = 128,
        .rot_v = 128,
    };

    // 1. Seal 4 pages (D=128 -> 4 K blocks + 16 V blocks = 20 grid_x, 4*8 = 32 grid_y)
    try mod.launchSealPage64(.{
        .k_in = 0x6000,
        .v_in = 0x7000,
        .page_ids = 0x8000,
        .num_seal_pages = 4,
        .pool = pool,
        .dtype = .bf16,
    }, null);
    try std.testing.expectEqual(@as(usize, 1), mock.launch_count);
    try std.testing.expectEqual(@as(usize, 2), mock.launches[0].func_id);
    try std.testing.expectEqual([3]u32{ 20, 32, 1 }, mock.launches[0].grid);
    try std.testing.expectEqual([3]u32{ 128, 1, 1 }, mock.launches[0].block);

    // 2. Split-KV decode (bs=1, H_q=32, H_kv=8, D=128, num_splits=8) -> Stage 1 + Stage 2 Reduce
    try mod.launchPagedDecode(.{
        .q = 0x9000,
        .pool = pool,
        .block_tables = 0xa000,
        .num_sealed_pages = 0xb000,
        .max_pages = 256,
        .batch_size = 1,
        .num_q_heads = 32,
        .sm_scale = 0.08838835,
        .v_skip_unrot = 0,
        .num_splits = 8,
        .dtype = .bf16,
        .out = 0xc000,
        .ws_ml = 0xd000,
        .ws_o = 0xe000,
    }, null);
    try std.testing.expectEqual(@as(usize, 3), mock.launch_count);
    try std.testing.expectEqual(@as(usize, 4), mock.launches[1].func_id);
    try std.testing.expectEqual([3]u32{ 8, 32, 1 }, mock.launches[1].grid);
    try std.testing.expectEqual(@as(usize, 6), mock.launches[2].func_id);
    try std.testing.expectEqual([3]u32{ 32, 1, 1 }, mock.launches[2].grid);
}

test "S4XKVModule validates invalid arguments" {
    var mock = MockDriverState{};
    const mod = try S4XKVModule.load(mock.vtable(), null);

    var bad_pool = PoolDevice{
        .k_q = 0x1000,
        .k_mu = 0x2000,
        .k_rms = 0x3000,
        .v_q = 0x4000,
        .v_rms = 0x5000,
        .num_pages = 16,
        .num_kv_heads = 8,
        .head_dim = 96,
        .rot_v = 64,
    };
    try std.testing.expectError(Error.InvalidHeadDim, bad_pool.validate());

    bad_pool.head_dim = 128;
    bad_pool.rot_v = 128;
    try std.testing.expectError(Error.InvalidGqaRatio, mod.launchPagedDecode(.{
        .q = 0x9000,
        .pool = bad_pool,
        .block_tables = 0xa000,
        .num_sealed_pages = 0xb000,
        .max_pages = 4,
        .batch_size = 1,
        .num_q_heads = 10, // not divisible by 8
        .sm_scale = 0.08838835,
        .dtype = .f16,
        .out = 0xc000,
    }, null));
}

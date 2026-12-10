//! WGSL compute emitters for shape, data-movement, and indexing operators:
//! `concat` (slice-copy), `expand`, `reshape`, `transpose`, `reverse`, `tile`,
//! `slice`, `split`, `pad`, `triangular`, `gather`, `gatherElements`, `gatherND`,
//! `scatterElements`, and `scatterND`.

use bytemuck::{Pod, Zeroable};

use super::codec::WGSL_CODEC_PREAMBLE;

/// Uniform parameters for `expand`, `reshape`, `transpose`, `reverse`, `tile`, `slice`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct StridedCopyParams {
    pub in_shape: [[u32; 4]; 2],
    pub in_strides: [[u32; 4]; 2],
    pub out_shape: [[u32; 4]; 2],
    pub out_strides: [[u32; 4]; 2],
    pub starts: [[u32; 4]; 2],
    pub step_strides: [[u32; 4]; 2],
    pub rank: u32,
    pub total_out: u32,
    pub reverse_mask: u32,
    pub tile_mode: u32,
    pub dtype: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

/// Uniform parameters for copying a whole tensor into a sub-slice of an output tensor (`concat` / `split`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct ConcatSliceParams {
    pub src_shape: [[u32; 4]; 2],
    pub src_strides: [[u32; 4]; 2],
    pub dst_strides: [[u32; 4]; 2],
    pub rank: u32,
    pub src_total: u32,
    pub axis: u32,
    pub axis_offset: u32,
    pub dtype: u32,
    pub dst_total: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// Uniform parameters for `pad`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PadParams {
    pub in_shape: [[u32; 4]; 2],
    pub in_strides: [[u32; 4]; 2],
    pub out_strides: [[u32; 4]; 2],
    pub begin_pad: [[u32; 4]; 2],
    pub rank: u32,
    pub total_out: u32,
    pub mode: u32, // 0=constant, 1=edge, 2=reflection, 3=symmetric
    pub dtype: u32,
    pub pad_value: f32,
    pub pad_value_lo: u32,
    pub pad_value_hi: u32,
    pub _pad2: u32,
}

/// Uniform parameters for `triangular`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct TriangularParams {
    pub rows: u32,
    pub cols: u32,
    pub total_elems: u32,
    pub upper: u32,
    pub diagonal: i32,
    pub dtype: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// Uniform parameters for `gather`, `gatherElements`, `gatherND`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GatherParams {
    pub in_shape: [[u32; 4]; 2],
    pub in_strides: [[u32; 4]; 2],
    pub idx_shape: [[u32; 4]; 2],
    pub idx_strides: [[u32; 4]; 2],
    pub out_shape: [[u32; 4]; 2],
    pub out_strides: [[u32; 4]; 2],
    pub in_rank: u32,
    pub idx_rank: u32,
    pub out_rank: u32,
    pub total_out: u32,
    pub axis: u32,
    pub kind: u32, // 0=gather, 1=gatherElements, 2=gatherND
    pub val_dtype: u32,
    pub idx_dtype: u32,
}

/// Uniform parameters for `scatterElements` and `scatterND`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct ScatterParams {
    pub out_shape: [[u32; 4]; 2],
    pub out_strides: [[u32; 4]; 2],
    pub idx_shape: [[u32; 4]; 2],
    pub idx_strides: [[u32; 4]; 2],
    pub upd_strides: [[u32; 4]; 2],
    pub out_rank: u32,
    pub idx_rank: u32,
    pub total_out: u32,
    pub num_updates: u32,
    pub axis: u32,
    pub kind: u32, // 0=scatterElements, 1=scatterND
    pub val_dtype: u32,
    pub idx_dtype: u32,
    pub slice_size: u32,
    pub idx_tuple_len: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// Emits unified `strided_copy` WGSL shader (`reshape`, `expand`, `transpose`, `reverse`, `tile`, `slice`).
pub fn emit_strided_copy_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
struct StridedCopyParams {{
    in_shape: array<vec4<u32>, 2>,
    in_strides: array<vec4<u32>, 2>,
    out_shape: array<vec4<u32>, 2>,
    out_strides: array<vec4<u32>, 2>,
    starts: array<vec4<u32>, 2>,
    step_strides: array<vec4<u32>, 2>,
    rank: u32,
    total_out: u32,
    reverse_mask: u32,
    tile_mode: u32,
    dtype: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}};

@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(2) var<uniform> params: StridedCopyParams;

fn src_linear_for(out_idx: u32) -> u32 {{
    if (params.rank == 0u) {{ return 0u; }}
    var rem = out_idx;
    var src_off = 0u;
    for (var d: u32 = 0u; d < params.rank; d = d + 1u) {{
        let s_out = vec8_get(params.out_strides, d);
        let coord = rem / s_out;
        rem = rem % s_out;
        var in_c = vec8_get(params.starts, d) + coord * vec8_get(params.step_strides, d);
        if (params.tile_mode != 0u) {{
            let dim_in = vec8_get(params.in_shape, d);
            in_c = in_c % dim_in;
        }}
        if ((params.reverse_mask & (1u << d)) != 0u) {{
            let dim_in = vec8_get(params.in_shape, d);
            in_c = (dim_in - 1u) - in_c;
        }}
        src_off = src_off + in_c * vec8_get(params.in_strides, d);
    }}
    return src_off;
}}

@compute @workgroup_size({workgroup_size})
fn webnn_strided_copy(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    if (is_64bit_dtype(params.dtype)) {{
        if (w >= params.total_out) {{ return; }}
        let src = src_linear_for(w);
        out_buf[w * 2u] = in_buf[src * 2u];
        out_buf[w * 2u + 1u] = in_buf[src * 2u + 1u];
        return;
    }}

    let epw = elems_per_word(params.dtype);
    let shift_bits = lane_bit_shift(params.dtype);
    let mask = select((1u << shift_bits) - 1u, 0xFFFFFFFFu, shift_bits == 0u);
    let base = w * epw;
    if (base >= params.total_out) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.total_out) {{ break; }}
        let src = src_linear_for(idx);
        let bits = (in_buf[src / epw] >> ((src % epw) * shift_bits)) & mask;
        packed = packed | (bits << (lane * shift_bits));
    }}
    out_buf[w] = packed;
}}
"#
    )
}

/// Emits `concat_gather_word` WGSL shader: builds each output word by picking from either the
/// existing `dst_buf` (or a previous pass) or `src_buf` where `coord[axis] in [axis_offset, axis_offset + src_dim)`.
/// Doing output-word-driven updates guarantees zero write races even for sub-32-bit packed types (`f16`, `i8`, `i4`)!
pub fn emit_concat_insert_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
struct ConcatSliceParams {{
    src_shape: array<vec4<u32>, 2>,
    src_strides: array<vec4<u32>, 2>,
    dst_strides: array<vec4<u32>, 2>,
    rank: u32,
    src_total: u32,
    axis: u32,
    axis_offset: u32,
    dtype: u32,
    dst_total: u32,
    _pad0: u32,
    _pad1: u32,
}};

@group(0) @binding(0) var<storage, read> prev_dst: array<u32>;
@group(0) @binding(1) var<storage, read> src_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(3) var<uniform> params: ConcatSliceParams;

fn concat_lane_bits(dst_idx: u32, shift_bits: u32, mask: u32, epw: u32) -> u32 {{
    var rem = dst_idx;
    var src_off = 0u;
    var in_range = true;
    let src_axis_dim = vec8_get(params.src_shape, params.axis);
    for (var d: u32 = 0u; d < params.rank; d = d + 1u) {{
        let s_dst = vec8_get(params.dst_strides, d);
        let c = rem / s_dst;
        rem = rem % s_dst;
        if (d == params.axis) {{
            if (c < params.axis_offset || c >= params.axis_offset + src_axis_dim) {{
                in_range = false;
            }} else {{
                src_off = src_off + (c - params.axis_offset) * vec8_get(params.src_strides, d);
            }}
        }} else {{
            src_off = src_off + c * vec8_get(params.src_strides, d);
        }}
    }}
    if (in_range) {{
        return (src_buf[src_off / epw] >> ((src_off % epw) * shift_bits)) & mask;
    }}
    return (prev_dst[dst_idx / epw] >> ((dst_idx % epw) * shift_bits)) & mask;
}}

@compute @workgroup_size({workgroup_size})
fn webnn_concat_insert(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    if (is_64bit_dtype(params.dtype)) {{
        if (w >= params.dst_total) {{ return; }}
        var rem = w;
        var src_off = 0u;
        var in_range = true;
        let src_axis_dim = vec8_get(params.src_shape, params.axis);
        for (var d: u32 = 0u; d < params.rank; d = d + 1u) {{
            let s_dst = vec8_get(params.dst_strides, d);
            let c = rem / s_dst;
            rem = rem % s_dst;
            if (d == params.axis) {{
                if (c < params.axis_offset || c >= params.axis_offset + src_axis_dim) {{
                    in_range = false;
                }} else {{
                    src_off = src_off + (c - params.axis_offset) * vec8_get(params.src_strides, d);
                }}
            }} else {{
                src_off = src_off + c * vec8_get(params.src_strides, d);
            }}
        }}
        if (in_range) {{
            out_buf[w * 2u] = src_buf[src_off * 2u];
            out_buf[w * 2u + 1u] = src_buf[src_off * 2u + 1u];
        }} else {{
            out_buf[w * 2u] = prev_dst[w * 2u];
            out_buf[w * 2u + 1u] = prev_dst[w * 2u + 1u];
        }}
        return;
    }}

    let epw = elems_per_word(params.dtype);
    let shift_bits = lane_bit_shift(params.dtype);
    let mask = select((1u << shift_bits) - 1u, 0xFFFFFFFFu, shift_bits == 0u);
    let base = w * epw;
    if (base >= params.dst_total) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.dst_total) {{ break; }}
        let bits = concat_lane_bits(idx, shift_bits, mask, epw);
        packed = packed | (bits << (lane * shift_bits));
    }}
    out_buf[w] = packed;
}}
"#
    )
}

/// Emits `pad` WGSL compute shader (`constant`, `edge`, `reflection`, `symmetric`).
pub fn emit_pad_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
struct PadParams {{
    in_shape: array<vec4<u32>, 2>,
    in_strides: array<vec4<u32>, 2>,
    out_strides: array<vec4<u32>, 2>,
    begin_pad: array<vec4<u32>, 2>,
    rank: u32,
    total_out: u32,
    mode: u32,
    dtype: u32,
    pad_value: f32,
    pad_value_lo: u32,
    pad_value_hi: u32,
    _pad2: u32,
}};

@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(2) var<uniform> params: PadParams;

fn reflect_coord(c_in: i32, dim: i32, include_edge: bool) -> u32 {{
    if (dim <= 1) {{ return 0u; }}
    var c = c_in;
    loop {{
        if (c >= 0 && c < dim) {{ break; }}
        if (c < 0) {{
            c = select(-c, -c - 1, include_edge);
        }} else {{
            c = select(2 * dim - 2 - c, 2 * dim - 1 - c, include_edge);
        }}
    }}
    return u32(c);
}}

fn pad_lane_bits(out_idx: u32, shift_bits: u32, mask: u32, epw: u32) -> u32 {{
    var rem = out_idx;
    var in_off = 0u;
    var is_const = false;
    for (var d: u32 = 0u; d < params.rank; d = d + 1u) {{
        let s_out = vec8_get(params.out_strides, d);
        let oc = rem / s_out;
        rem = rem % s_out;
        let dim = i32(vec8_get(params.in_shape, d));
        let ic = i32(oc) - i32(vec8_get(params.begin_pad, d));
        var mapped = 0u;
        if (ic >= 0 && ic < dim) {{
            mapped = u32(ic);
        }} else if (params.mode == 0u) {{
            is_const = true;
            break;
        }} else if (params.mode == 1u) {{
            mapped = u32(clamp(ic, 0, dim - 1));
        }} else if (params.mode == 2u) {{
            mapped = reflect_coord(ic, dim, false);
        }} else {{
            mapped = reflect_coord(ic, dim, true);
        }}
        in_off = in_off + mapped * vec8_get(params.in_strides, d);
    }}
    if (is_const) {{
        if (params.dtype == DTYPE_I32 || params.dtype == DTYPE_I8 || params.dtype == DTYPE_I4) {{
            return encode_i32_to_lane_bits(bitcast<i32>(params.pad_value_lo), params.dtype);
        }}
        if (params.dtype == DTYPE_U32 || params.dtype == DTYPE_U8 || params.dtype == DTYPE_U4) {{
            return encode_u32_to_lane_bits(params.pad_value_lo, params.dtype);
        }}
        return encode_f32_to_lane_bits(params.pad_value, params.dtype);
    }}
    return (in_buf[in_off / epw] >> ((in_off % epw) * shift_bits)) & mask;
}}

@compute @workgroup_size({workgroup_size})
fn webnn_pad(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    if (is_64bit_dtype(params.dtype)) {{
        if (w >= params.total_out) {{ return; }}
        var rem = w;
        var in_off = 0u;
        var is_const = false;
        for (var d: u32 = 0u; d < params.rank; d = d + 1u) {{
            let s_out = vec8_get(params.out_strides, d);
            let oc = rem / s_out;
            rem = rem % s_out;
            let dim = i32(vec8_get(params.in_shape, d));
            let ic = i32(oc) - i32(vec8_get(params.begin_pad, d));
            var mapped = 0u;
            if (ic >= 0 && ic < dim) {{ mapped = u32(ic); }}
            else if (params.mode == 0u) {{ is_const = true; break; }}
            else if (params.mode == 1u) {{ mapped = u32(clamp(ic, 0, dim - 1)); }}
            else if (params.mode == 2u) {{ mapped = reflect_coord(ic, dim, false); }}
            else {{ mapped = reflect_coord(ic, dim, true); }}
            in_off = in_off + mapped * vec8_get(params.in_strides, d);
        }}
        if (is_const) {{
            out_buf[w * 2u] = params.pad_value_lo;
            out_buf[w * 2u + 1u] = params.pad_value_hi;
        }} else {{
            out_buf[w * 2u] = in_buf[in_off * 2u];
            out_buf[w * 2u + 1u] = in_buf[in_off * 2u + 1u];
        }}
        return;
    }}

    let epw = elems_per_word(params.dtype);
    let shift_bits = lane_bit_shift(params.dtype);
    let mask = select((1u << shift_bits) - 1u, 0xFFFFFFFFu, shift_bits == 0u);
    let base = w * epw;
    if (base >= params.total_out) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.total_out) {{ break; }}
        let bits = pad_lane_bits(idx, shift_bits, mask, epw);
        packed = packed | (bits << (lane * shift_bits));
    }}
    out_buf[w] = packed;
}}
"#
    )
}

/// Emits `triangular` WGSL compute shader (`upper` / lower with `diagonal` offset).
pub fn emit_triangular_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
struct TriangularParams {{
    rows: u32,
    cols: u32,
    total_elems: u32,
    upper: u32,
    diagonal: i32,
    dtype: u32,
    _pad0: u32,
    _pad1: u32,
}};

@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(2) var<uniform> params: TriangularParams;

fn keep_tri(idx: u32) -> bool {{
    let rc = params.rows * params.cols;
    let mat_idx = idx % rc;
    let r = i32(mat_idx / params.cols);
    let c = i32(mat_idx % params.cols);
    if (params.upper != 0u) {{
        return c - r >= params.diagonal;
    }} else {{
        return c - r <= params.diagonal;
    }}
}}

@compute @workgroup_size({workgroup_size})
fn webnn_triangular(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    if (is_64bit_dtype(params.dtype)) {{
        if (w >= params.total_elems) {{ return; }}
        if (keep_tri(w)) {{
            out_buf[w * 2u] = in_buf[w * 2u];
            out_buf[w * 2u + 1u] = in_buf[w * 2u + 1u];
        }} else {{
            out_buf[w * 2u] = 0u;
            out_buf[w * 2u + 1u] = 0u;
        }}
        return;
    }}
    let epw = elems_per_word(params.dtype);
    let shift_bits = lane_bit_shift(params.dtype);
    let mask = select((1u << shift_bits) - 1u, 0xFFFFFFFFu, shift_bits == 0u);
    let base = w * epw;
    if (base >= params.total_elems) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.total_elems) {{ break; }}
        let in_bits = (in_buf[idx / epw] >> ((idx % epw) * shift_bits)) & mask;
        let bits = select(0u, in_bits, keep_tri(idx));
        packed = packed | (bits << (lane * shift_bits));
    }}
    out_buf[w] = packed;
}}
"#
    )
}

/// Emits unified `gather`, `gatherElements`, and `gatherND` WGSL compute shader.
pub fn emit_gather_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
struct GatherParams {{
    in_shape: array<vec4<u32>, 2>,
    in_strides: array<vec4<u32>, 2>,
    idx_shape: array<vec4<u32>, 2>,
    idx_strides: array<vec4<u32>, 2>,
    out_shape: array<vec4<u32>, 2>,
    out_strides: array<vec4<u32>, 2>,
    in_rank: u32,
    idx_rank: u32,
    out_rank: u32,
    total_out: u32,
    axis: u32,
    kind: u32,
    val_dtype: u32,
    idx_dtype: u32,
}};

@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read> idx_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(3) var<uniform> params: GatherParams;

fn load_index(pos: u32, dim: u32) -> u32 {{
    var raw_i = 0;
    if (params.idx_dtype == DTYPE_I64 || params.idx_dtype == DTYPE_U64) {{
        let lo = idx_buf[pos * 2u];
        let hi = idx_buf[pos * 2u + 1u];
        if (params.idx_dtype == DTYPE_I64 && (hi & 0x80000000u) != 0u) {{
            raw_i = bitcast<i32>(lo);
        }} else {{
            return min(lo, dim - 1u);
        }}
    }} else if (params.idx_dtype == DTYPE_U32) {{
        return min(idx_buf[pos], dim - 1u);
    }} else {{
        raw_i = bitcast<i32>(idx_buf[pos]);
    }}
    let d_i = i32(dim);
    let wrapped = select(raw_i, raw_i + d_i, raw_i < 0);
    return u32(clamp(wrapped, 0, d_i - 1));
}}

fn gather_src_linear(out_idx: u32) -> u32 {{
    if (params.kind == 0u) {{
        // gather(input, indices, axis): output shape = in[..axis] ++ idx[..] ++ in[axis+1..]
        var rem = out_idx;
        var in_off = 0u;
        var idx_off = 0u;
        for (var d: u32 = 0u; d < params.out_rank; d = d + 1u) {{
            let s_out = vec8_get(params.out_strides, d);
            let c = rem / s_out;
            rem = rem % s_out;
            if (d < params.axis) {{
                in_off = in_off + c * vec8_get(params.in_strides, d);
            }} else if (d < params.axis + params.idx_rank) {{
                idx_off = idx_off + c * vec8_get(params.idx_strides, d - params.axis);
            }} else {{
                let in_d = d + 1u - params.idx_rank;
                in_off = in_off + c * vec8_get(params.in_strides, in_d);
            }}
        }}
        let g_idx = load_index(idx_off, vec8_get(params.in_shape, params.axis));
        return in_off + g_idx * vec8_get(params.in_strides, params.axis);
    }}

    if (params.kind == 1u) {{
        // gatherElements(input, indices, axis)
        var rem = out_idx;
        var in_off = 0u;
        for (var d: u32 = 0u; d < params.out_rank; d = d + 1u) {{
            let s_out = vec8_get(params.out_strides, d);
            let c = rem / s_out;
            rem = rem % s_out;
            if (d != params.axis) {{
                in_off = in_off + c * vec8_get(params.in_strides, d);
            }}
        }}
        let g_idx = load_index(out_idx, vec8_get(params.in_shape, params.axis));
        return in_off + g_idx * vec8_get(params.in_strides, params.axis);
    }}

    // gatherND: idx_shape[-1] == K (`params.axis` carries K)
    let k = params.axis;
    let slice_dims = params.in_rank - k;
    let idx_prefix_rank = params.idx_rank - 1u;
    var rem = out_idx;
    var idx_base = 0u;
    var in_off = 0u;
    for (var d: u32 = 0u; d < params.out_rank; d = d + 1u) {{
        let s_out = vec8_get(params.out_strides, d);
        let c = rem / s_out;
        rem = rem % s_out;
        if (d < idx_prefix_rank) {{
            idx_base = idx_base + c * vec8_get(params.idx_strides, d);
        }} else {{
            let in_d = k + (d - idx_prefix_rank);
            in_off = in_off + c * vec8_get(params.in_strides, in_d);
        }}
    }}
    for (var j: u32 = 0u; j < k; j = j + 1u) {{
        let coord = load_index(idx_base + j, vec8_get(params.in_shape, j));
        in_off = in_off + coord * vec8_get(params.in_strides, j);
    }}
    let _unused = slice_dims;
    return in_off;
}}

@compute @workgroup_size({workgroup_size})
fn webnn_gather(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    if (is_64bit_dtype(params.val_dtype)) {{
        if (w >= params.total_out) {{ return; }}
        let src = gather_src_linear(w);
        out_buf[w * 2u] = in_buf[src * 2u];
        out_buf[w * 2u + 1u] = in_buf[src * 2u + 1u];
        return;
    }}
    let epw = elems_per_word(params.val_dtype);
    let shift_bits = lane_bit_shift(params.val_dtype);
    let mask = select((1u << shift_bits) - 1u, 0xFFFFFFFFu, shift_bits == 0u);
    let base = w * epw;
    if (base >= params.total_out) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.total_out) {{ break; }}
        let src = gather_src_linear(idx);
        let bits = (in_buf[src / epw] >> ((src % epw) * shift_bits)) & mask;
        packed = packed | (bits << (lane * shift_bits));
    }}
    out_buf[w] = packed;
}}
"#
    )
}

/// Emits race-free `scatterElements` and `scatterND` WGSL compute shader.
pub fn emit_scatter_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
struct ScatterParams {{
    out_shape: array<vec4<u32>, 2>,
    out_strides: array<vec4<u32>, 2>,
    idx_shape: array<vec4<u32>, 2>,
    idx_strides: array<vec4<u32>, 2>,
    upd_strides: array<vec4<u32>, 2>,
    out_rank: u32,
    idx_rank: u32,
    total_out: u32,
    num_updates: u32,
    axis: u32,
    kind: u32,
    val_dtype: u32,
    idx_dtype: u32,
    slice_size: u32,
    idx_tuple_len: u32,
    _pad0: u32,
    _pad1: u32,
}};

@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read> idx_buf: array<u32>;
@group(0) @binding(2) var<storage, read> upd_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(4) var<uniform> params: ScatterParams;

fn load_scatter_index(pos: u32, dim: u32) -> u32 {{
    var raw_i = 0;
    if (params.idx_dtype == DTYPE_I64 || params.idx_dtype == DTYPE_U64) {{
        let lo = idx_buf[pos * 2u];
        let hi = idx_buf[pos * 2u + 1u];
        if (params.idx_dtype == DTYPE_I64 && (hi & 0x80000000u) != 0u) {{
            raw_i = bitcast<i32>(lo);
        }} else {{
            return min(lo, dim - 1u);
        }}
    }} else if (params.idx_dtype == DTYPE_U32) {{
        return min(idx_buf[pos], dim - 1u);
    }} else {{
        raw_i = bitcast<i32>(idx_buf[pos]);
    }}
    let d_i = i32(dim);
    let wrapped = select(raw_i, raw_i + d_i, raw_i < 0);
    return u32(clamp(wrapped, 0, d_i - 1));
}}

// Returns (found: bool, update_linear_idx: u32) as vec2<u32>
fn find_scatter_source(out_idx: u32) -> vec2<u32> {{
    if (params.kind == 0u) {{
        // scatterElements along params.axis
        let axis_out_dim = vec8_get(params.out_shape, params.axis);
        let axis_idx_dim = vec8_get(params.idx_shape, params.axis);
        let axis_stride = vec8_get(params.idx_strides, params.axis);
        var rem = out_idx;
        var out_axis_c = 0u;
        var idx_base = 0u;
        for (var d: u32 = 0u; d < params.out_rank; d = d + 1u) {{
            let s_out = vec8_get(params.out_strides, d);
            let c = rem / s_out;
            rem = rem % s_out;
            if (d == params.axis) {{
                out_axis_c = c;
            }} else {{
                if (c >= vec8_get(params.idx_shape, d)) {{
                    return vec2<u32>(0u, 0u);
                }}
                idx_base = idx_base + c * vec8_get(params.idx_strides, d);
            }}
        }}
        for (var kk: i32 = i32(axis_idx_dim) - 1; kk >= 0; kk = kk - 1) {{
            let pos = idx_base + u32(kk) * axis_stride;
            if (load_scatter_index(pos, axis_out_dim) == out_axis_c) {{
                return vec2<u32>(1u, pos);
            }}
        }}
        return vec2<u32>(0u, 0u);
    }}

    // scatterND: check updates in reverse order for last-write-wins
    let slice_off = out_idx % params.slice_size;
    let out_prefix_base = out_idx - slice_off;
    for (var uu: i32 = i32(params.num_updates) - 1; uu >= 0; uu = uu - 1) {{
        let u = u32(uu);
        let idx_base = u * params.idx_tuple_len;
        var target_prefix = 0u;
        for (var j: u32 = 0u; j < params.idx_tuple_len; j = j + 1u) {{
            let coord = load_scatter_index(idx_base + j, vec8_get(params.out_shape, j));
            target_prefix = target_prefix + coord * vec8_get(params.out_strides, j);
        }}
        if (target_prefix == out_prefix_base) {{
            return vec2<u32>(1u, u * params.slice_size + slice_off);
        }}
    }}
    return vec2<u32>(0u, 0u);
}}

@compute @workgroup_size({workgroup_size})
fn webnn_scatter(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    if (is_64bit_dtype(params.val_dtype)) {{
        if (w >= params.total_out) {{ return; }}
        let hit = find_scatter_source(w);
        if (hit.x != 0u) {{
            out_buf[w * 2u] = upd_buf[hit.y * 2u];
            out_buf[w * 2u + 1u] = upd_buf[hit.y * 2u + 1u];
        }} else {{
            out_buf[w * 2u] = in_buf[w * 2u];
            out_buf[w * 2u + 1u] = in_buf[w * 2u + 1u];
        }}
        return;
    }}
    let epw = elems_per_word(params.val_dtype);
    let shift_bits = lane_bit_shift(params.val_dtype);
    let mask = select((1u << shift_bits) - 1u, 0xFFFFFFFFu, shift_bits == 0u);
    let base = w * epw;
    if (base >= params.total_out) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.total_out) {{ break; }}
        let hit = find_scatter_source(idx);
        var bits = 0u;
        if (hit.x != 0u) {{
            bits = (upd_buf[hit.y / epw] >> ((hit.y % epw) * shift_bits)) & mask;
        }} else {{
            bits = (in_buf[idx / epw] >> ((idx % epw) * shift_bits)) & mask;
        }}
        packed = packed | (bits << (lane * shift_bits));
    }}
    out_buf[w] = packed;
}}
"#
    )
}

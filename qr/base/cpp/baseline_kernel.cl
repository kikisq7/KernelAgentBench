// Unblocked Householder QR on the augmented matrix [A | I], row-major, leading
// dimension ld = n + m. k is the 0-based column being eliminated and
// len = m - k is the length of the reflector.
//
// make_reflector builds the unit reflector v from B[k:, k] in one work-group:
//   v = x / ||x||;  v[0] += copysign(1, v[0]);  v /= ||v||
// An active column whose norm is exactly zero gives v = 0, which makes the
// following apply a no-op: the column is skipped, as in the other baselines.
// apply_householder applies B[k:, j] -= 2 (v . B[k:, j]) v with one work-item
// per active column j >= k.
//
// -DQR_FLOAT selects Float32. The default is Float64.

#ifdef QR_FLOAT
typedef float qr_real;
#else
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double qr_real;
#endif

// Sum of the work-group's per-item values, valid in every item on return.
qr_real group_sum(qr_real partial, __local qr_real* scratch) {
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    scratch[lid] = partial;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = lsz / 2; stride > 0; stride /= 2) {
        if (lid < stride) {
            scratch[lid] += scratch[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const qr_real total = scratch[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return total;
}

__kernel void make_reflector(
    __global const qr_real* B, __global qr_real* v, const int ld, const int k, const int m
) {
    __local qr_real scratch[256];
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    const int len = m - k;

    qr_real acc = (qr_real)0;
    for (int i = lid; i < len; i += lsz) {
        const qr_real x = B[(k + i) * ld + k];
        acc += x * x;
    }
    const qr_real s = sqrt(group_sum(acc, scratch));

    if (s == (qr_real)0) {
        for (int i = lid; i < len; i += lsz) {
            v[i] = (qr_real)0;
        }
        return;
    }

    for (int i = lid; i < len; i += lsz) {
        v[i] = B[(k + i) * ld + k] / s;
    }
    if (lid == 0) {
        v[0] += copysign((qr_real)1, v[0]);   // avoid cancellation
    }
    // Item 0 owns v[0]; every other element is read by the item that wrote it.
    acc = (qr_real)0;
    for (int i = lid; i < len; i += lsz) {
        acc += v[i] * v[i];
    }
    const qr_real norm = sqrt(group_sum(acc, scratch));
    for (int i = lid; i < len; i += lsz) {
        v[i] /= norm;
    }
}

__kernel void apply_householder(
    __global qr_real* B, __global const qr_real* v, const int ld, const int ncols, const int k, const int m
) {
    const int j = k + (int)get_global_id(0);     // one work-item per active column
    if (j >= ncols) {
        return;
    }
    const int len = m - k;
    qr_real d = (qr_real)0;
    for (int i = 0; i < len; ++i) {
        d += v[i] * B[(k + i) * ld + j];
    }
    for (int i = 0; i < len; ++i) {
        B[(k + i) * ld + j] -= (qr_real)2 * d * v[i];
    }
}

/* Hot parallel streaming Parquet string decoder worker (-O1). */
#include "native_parquet_internal.h"

typedef struct {
    ParquetStreamPlan *plan;
    void *const *offs_ptrs;
    int offsets_is_i64;
    uint8_t *const *data_ptrs;
    int64_t *out_actual_bytes;
    int64_t *out_null_counts;
    _Atomic int failed;
} PqStreamCtx;

static void pq_stream_worker(int32_t tid, void *arg) {
    PqStreamCtx *ctx = (PqStreamCtx *)arg;
    ParquetStreamPlan *plan = ctx->plan;
    if (tid >= plan->num_parts) return;
    StreamPart *part = &plan->parts[tid];
    uint8_t *dst_data = ctx->data_ptrs[tid];
    void *dst_offs = ctx->offs_ptrs[tid];
    hint_hugepage(dst_data, (size_t)part->max_bytes);

    /* Find max PLAIN Snappy page size in this partition for a single reusable L3-hot scratch buffer. */
    size_t max_scratch = 0;
    if (plan->compression == PQ_COMP_SNAPPY) {
        for (size_t pi = part->page_start; pi < part->page_end; ++pi) {
            if (plan->pages[pi].desc.encoding == PQ_ENC_PLAIN &&
                (size_t)plan->pages[pi].desc.uncomp_size > max_scratch) {
                max_scratch = (size_t)plan->pages[pi].desc.uncomp_size;
            }
        }
    }
    uint8_t *scratch = max_scratch ? (uint8_t *)malloc(max_scratch) : NULL;
    if (max_scratch && !scratch) { atomic_store(&ctx->failed, 1); return; }

    int64_t rcur = 0;
    int64_t bcur = 0;
    int64_t ntot = 0;
    int64_t max_b = part->max_bytes;

    for (size_t pi = part->page_start; pi < part->page_end; ++pi) {
        if (atomic_load_explicit(&ctx->failed, memory_order_relaxed)) break;
        DecodedPage *pg = &plan->pages[pi];
        pg->row_start = rcur;
        int32_t nv = pg->desc.num_values;

        if (pg->desc.encoding == PQ_ENC_PLAIN) {
            const uint8_t *src = plan->file_data + pg->desc.data_offset;
            size_t comp_sz = (size_t)pg->desc.comp_size;
            size_t uncomp_sz = (size_t)pg->desc.uncomp_size;
            const uint8_t *raw = NULL;
            if (plan->compression == PQ_COMP_UNCOMPRESSED) {
                if (comp_sz != uncomp_sz) { atomic_store(&ctx->failed, 1); break; }
                raw = src;
            } else {
                if (!pq_snappy_decompress(src, comp_sz, scratch, uncomp_sz)) {
                    atomic_store(&ctx->failed, 1);
                    break;
                }
                raw = scratch;
            }
            size_t pos = 0;
            if (plan->max_def_level == 1) {
                if (pos + 4 > uncomp_sz) { atomic_store(&ctx->failed, 1); break; }
                uint32_t def_len = rd_le32(raw + pos);
                pos += 4;
                if (def_len > uncomp_sz - pos ||
                    !pq_decode_def_levels(raw + pos, def_len, nv, &pg->valid, &pg->null_count)) {
                    atomic_store(&ctx->failed, 1);
                    break;
                }
                pos += def_len;
            }
            ntot += pg->null_count;
            const uint8_t *valid = pg->valid;
            const uint8_t *p = raw + pos;
            const uint8_t *pend = raw + uncomp_sz;

            if (!ctx->offsets_is_i64) {
                int32_t *offs = (int32_t *)dst_offs;
                if (!valid) {
                    for (int32_t i = 0; i < nv; ++i) {
                        offs[rcur + i] = (int32_t)bcur;
                        if (__builtin_expect((size_t)(pend - p) < 4, 0)) { atomic_store(&ctx->failed, 1); break; }
                        uint32_t slen = rd_le32(p);
                        p += 4;
                        if (__builtin_expect(slen > (size_t)(pend - p) || bcur + slen > max_b, 0)) {
                            atomic_store(&ctx->failed, 1);
                            break;
                        }
                        if (slen) memcpy(dst_data + bcur, p, slen);
                        p += slen;
                        bcur += slen;
                    }
                } else {
                    for (int32_t i = 0; i < nv; ++i) {
                        offs[rcur + i] = (int32_t)bcur;
                        if (valid[i]) {
                            if ((size_t)(pend - p) < 4) { atomic_store(&ctx->failed, 1); break; }
                            uint32_t slen = rd_le32(p);
                            p += 4;
                            if (slen > (size_t)(pend - p) || bcur + slen > max_b) {
                                atomic_store(&ctx->failed, 1);
                                break;
                            }
                            if (slen) memcpy(dst_data + bcur, p, slen);
                            p += slen;
                            bcur += slen;
                        }
                    }
                }
            } else {
                int64_t *offs = (int64_t *)dst_offs;
                if (!valid) {
                    for (int32_t i = 0; i < nv; ++i) {
                        offs[rcur + i] = bcur;
                        if (__builtin_expect((size_t)(pend - p) < 4, 0)) { atomic_store(&ctx->failed, 1); break; }
                        uint32_t slen = rd_le32(p);
                        p += 4;
                        if (__builtin_expect(slen > (size_t)(pend - p) || bcur + slen > max_b, 0)) {
                            atomic_store(&ctx->failed, 1);
                            break;
                        }
                        if (slen) memcpy(dst_data + bcur, p, slen);
                        p += slen;
                        bcur += slen;
                    }
                } else {
                    for (int32_t i = 0; i < nv; ++i) {
                        offs[rcur + i] = bcur;
                        if (valid[i]) {
                            if ((size_t)(pend - p) < 4) { atomic_store(&ctx->failed, 1); break; }
                            uint32_t slen = rd_le32(p);
                            p += 4;
                            if (slen > (size_t)(pend - p) || bcur + slen > max_b) {
                                atomic_store(&ctx->failed, 1);
                                break;
                            }
                            if (slen) memcpy(dst_data + bcur, p, slen);
                            p += slen;
                            bcur += slen;
                        }
                    }
                }
            }
        } else {
            /* Pre-decoded dictionary page. */
            ntot += pg->null_count;
            const uint8_t *valid = pg->valid;
            const uint32_t *idxs = pg->dict_indices;
            int32_t di = 0;
            if (!ctx->offsets_is_i64) {
                int32_t *offs = (int32_t *)dst_offs;
                for (int32_t i = 0; i < nv; ++i) {
                    offs[rcur + i] = (int32_t)bcur;
                    if (!valid || valid[i]) {
                        uint32_t idx = idxs[di++];
                        uint32_t slen = plan->dict_lens[idx];
                        if (slen) memcpy(dst_data + bcur, plan->dict_ptrs[idx], slen);
                        bcur += slen;
                    }
                }
            } else {
                int64_t *offs = (int64_t *)dst_offs;
                for (int32_t i = 0; i < nv; ++i) {
                    offs[rcur + i] = bcur;
                    if (!valid || valid[i]) {
                        uint32_t idx = idxs[di++];
                        uint32_t slen = plan->dict_lens[idx];
                        if (slen) memcpy(dst_data + bcur, plan->dict_ptrs[idx], slen);
                        bcur += slen;
                    }
                }
            }
            free(pg->dict_indices);
            pg->dict_indices = NULL;
        }
        rcur += nv;
    }

    free(scratch);
    if (ctx->offsets_is_i64) {
        ((int64_t *)dst_offs)[rcur] = bcur;
    } else {
        ((int32_t *)dst_offs)[rcur] = (int32_t)bcur;
    }
    part->actual_bytes = bcur;
    part->null_count = ntot;
    ctx->out_actual_bytes[tid] = bcur;
    ctx->out_null_counts[tid] = ntot;
}

HALO_EXPORT int parquet_stream_string_chunk(
    void *handle,
    void *const *offs_ptrs,
    int offsets_is_i64,
    uint8_t *const *data_ptrs,
    int64_t *out_actual_bytes,
    int64_t *out_null_counts
) {
    ParquetStreamPlan *plan = (ParquetStreamPlan *)handle;
    PqStreamCtx ctx = {plan, offs_ptrs, offsets_is_i64, data_ptrs, out_actual_bytes, out_null_counts, 0};
    atomic_init(&ctx.failed, 0);
    run_parallel(plan->num_parts, pq_stream_worker, &ctx);
    return atomic_load(&ctx.failed) == 0 ? 1 : 0;
}

HALO_EXPORT void pq_stream_pack_validity(void *handle, int32_t part_idx, uint8_t *out_validity) {
    ParquetStreamPlan *plan = (ParquetStreamPlan *)handle;
    const StreamPart *part = &plan->parts[part_idx];
    size_t nbytes = ((size_t)part->num_rows + 7u) >> 3;
    memset(out_validity, 0xFF, nbytes);
    for (size_t pi = part->page_start; pi < part->page_end; ++pi) {
        const DecodedPage *pg = &plan->pages[pi];
        if (!pg->valid) continue;
        int64_t r0 = pg->row_start;
        int32_t nv = pg->desc.num_values;
        for (int32_t i = 0; i < nv; ++i) {
            if (!pg->valid[i]) {
                size_t bit = (size_t)(r0 + i);
                out_validity[bit >> 3] &= (uint8_t)~(1u << (bit & 7u));
            }
        }
    }
}

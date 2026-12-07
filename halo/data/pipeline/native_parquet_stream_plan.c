/* Thrift compact protocol page header parser & streaming Parquet partition planner (-O0). */
#include "native_parquet_internal.h"

static bool thrift_skip(const uint8_t *buf, size_t end, size_t *pos, uint8_t ftype, int depth) {
    if (depth > 16) return false;
    uint64_t v = 0;
    switch (ftype) {
        case 1:
        case 2:
            return true;
        case 3:
            if (*pos + 1 > end) return false;
            *pos += 1;
            return true;
        case 4:
        case 5:
        case 6:
            return rd_varint(buf, end, pos, &v);
        case 7:
            if (*pos + 8 > end) return false;
            *pos += 8;
            return true;
        case 8:
            if (!rd_varint(buf, end, pos, &v)) return false;
            if (v > end - *pos) return false;
            *pos += (size_t)v;
            return true;
        case 9:
        case 10: {
            if (*pos >= end) return false;
            uint8_t b = buf[(*pos)++];
            uint64_t sz = b >> 4;
            uint8_t et = b & 0x0Fu;
            if (sz == 15 && !rd_varint(buf, end, pos, &sz)) return false;
            for (uint64_t i = 0; i < sz; ++i) {
                if (!thrift_skip(buf, end, pos, et, depth + 1)) return false;
            }
            return true;
        }
        case 11: {
            uint64_t sz = 0;
            if (!rd_varint(buf, end, pos, &sz)) return false;
            if (sz == 0) return true;
            if (*pos >= end) return false;
            uint8_t kv = buf[(*pos)++];
            for (uint64_t i = 0; i < sz; ++i) {
                if (!thrift_skip(buf, end, pos, kv >> 4, depth + 1)) return false;
                if (!thrift_skip(buf, end, pos, kv & 0x0Fu, depth + 1)) return false;
            }
            return true;
        }
        case 12: {
            int64_t fid = 0;
            while (*pos < end) {
                uint8_t b = buf[(*pos)++];
                if (b == 0) return true;
                uint8_t delta = b >> 4;
                uint8_t t = b & 0x0Fu;
                if (delta == 0) {
                    if (!rd_varint(buf, end, pos, &v)) return false;
                    fid = zigzag_i64(v);
                } else {
                    fid += delta;
                }
                (void)fid;
                if (!thrift_skip(buf, end, pos, t, depth + 1)) return false;
            }
            return false;
        }
        default:
            return false;
    }
}

bool pq_parse_page_header(const uint8_t *buf, size_t end, size_t *pos, PageDesc *out) {
    memset(out, 0, sizeof(*out));
    out->page_type = -1;
    out->encoding = -1;
    out->def_encoding = -1;
    int64_t fid = 0;
    uint64_t v = 0;
    while (*pos < end) {
        uint8_t b = buf[(*pos)++];
        if (b == 0) {
            out->data_offset = *pos;
            return out->page_type >= 0 && out->uncomp_size >= 0 && out->comp_size >= 0 && out->num_values >= 0;
        }
        uint8_t delta = b >> 4;
        uint8_t t = b & 0x0Fu;
        if (delta == 0) {
            if (!rd_varint(buf, end, pos, &v)) return false;
            fid = zigzag_i64(v);
        } else {
            fid += delta;
        }
        if ((fid == 1 || fid == 2 || fid == 3) && t == 5) {
            if (!rd_varint(buf, end, pos, &v)) return false;
            int64_t iv = zigzag_i64(v);
            if (iv < 0 || iv > INT32_MAX) return false;
            if (fid == 1) out->page_type = (int32_t)iv;
            else if (fid == 2) out->uncomp_size = (int32_t)iv;
            else out->comp_size = (int32_t)iv;
        } else if (fid == 5 && t == 12) {
            int64_t sfid = 0;
            while (*pos < end) {
                uint8_t sb = buf[(*pos)++];
                if (sb == 0) break;
                uint8_t sd = sb >> 4;
                uint8_t st = sb & 0x0Fu;
                if (sd == 0) {
                    if (!rd_varint(buf, end, pos, &v)) return false;
                    sfid = zigzag_i64(v);
                } else {
                    sfid += sd;
                }
                if ((sfid == 1 || sfid == 2 || sfid == 3) && st == 5) {
                    if (!rd_varint(buf, end, pos, &v)) return false;
                    int64_t iv = zigzag_i64(v);
                    if (iv < 0 || iv > INT32_MAX) return false;
                    if (sfid == 1) out->num_values = (int32_t)iv;
                    else if (sfid == 2) out->encoding = (int32_t)iv;
                    else out->def_encoding = (int32_t)iv;
                } else {
                    if (!thrift_skip(buf, end, pos, st, 1)) return false;
                }
            }
        } else if (fid == 7 && t == 12) {
            int64_t sfid = 0;
            while (*pos < end) {
                uint8_t sb = buf[(*pos)++];
                if (sb == 0) break;
                uint8_t sd = sb >> 4;
                uint8_t st = sb & 0x0Fu;
                if (sd == 0) {
                    if (!rd_varint(buf, end, pos, &v)) return false;
                    sfid = zigzag_i64(v);
                } else {
                    sfid += sd;
                }
                if ((sfid == 1 || sfid == 2) && st == 5) {
                    if (!rd_varint(buf, end, pos, &v)) return false;
                    int64_t iv = zigzag_i64(v);
                    if (iv < 0 || iv > INT32_MAX) return false;
                    if (sfid == 1) out->num_values = (int32_t)iv;
                    else out->encoding = (int32_t)iv;
                } else {
                    if (!thrift_skip(buf, end, pos, st, 1)) return false;
                }
            }
        } else {
            if (!thrift_skip(buf, end, pos, t, 1)) return false;
        }
    }
    return false;
}

HALO_EXPORT void pq_stream_destroy(void *handle) {
    if (!handle) return;
    ParquetStreamPlan *plan = (ParquetStreamPlan *)handle;
    for (size_t i = 0; i < plan->num_pages; ++i) {
        free(plan->pages[i].valid);
        free(plan->pages[i].dict_indices);
    }
    free(plan->pages);
    free(plan->parts);
    free(plan->dict_owned);
    free(plan->dict_ptrs);
    free(plan->dict_lens);
    free(plan);
}

HALO_EXPORT void *parquet_plan_stream_string_chunk(
    const uint8_t *file_data,
    size_t file_size,
    int64_t chunk_start,
    int64_t chunk_end,
    int64_t expected_values,
    int max_def_level,
    int compression,
    int32_t max_parts
) {
    if (!file_data || chunk_start < 0 || chunk_end < chunk_start || (size_t)chunk_end > file_size ||
        expected_values <= 0 || (max_def_level != 0 && max_def_level != 1) ||
        (compression != PQ_COMP_UNCOMPRESSED && compression != PQ_COMP_SNAPPY) || max_parts < 1) {
        return NULL;
    }

    ParquetStreamPlan *plan = (ParquetStreamPlan *)calloc(1, sizeof(ParquetStreamPlan));
    if (!plan) return NULL;
    plan->file_data = file_data;
    plan->max_def_level = max_def_level;
    plan->compression = compression;

    size_t pos = (size_t)chunk_start;
    size_t end = (size_t)chunk_end;
    bool has_dict = false;
    PageDesc dict_desc;
    size_t cap = 64;
    plan->pages = (DecodedPage *)calloc(cap, sizeof(DecodedPage));
    if (!plan->pages) { pq_stream_destroy(plan); return NULL; }

    int64_t total_rows = 0;
    int64_t plain_bytes = 0;
    int64_t total_uncomp = 0;
    while (pos < end) {
        PageDesc desc;
        if (!pq_parse_page_header(file_data, end, &pos, &desc)) { pq_stream_destroy(plan); return NULL; }
        if ((size_t)desc.comp_size > end - pos) { pq_stream_destroy(plan); return NULL; }
        pos += (size_t)desc.comp_size;
        if (desc.page_type == PQ_PAGE_DICT) {
            if (has_dict || (desc.encoding != PQ_ENC_PLAIN && desc.encoding != PQ_ENC_PLAIN_DICT)) {
                pq_stream_destroy(plan);
                return NULL;
            }
            dict_desc = desc;
            has_dict = true;
        } else if (desc.page_type == PQ_PAGE_DATA) {
            if (max_def_level == 1 && desc.def_encoding != PQ_ENC_RLE) { pq_stream_destroy(plan); return NULL; }
            if (desc.encoding != PQ_ENC_PLAIN && desc.encoding != PQ_ENC_RLE_DICT &&
                desc.encoding != PQ_ENC_PLAIN_DICT) {
                pq_stream_destroy(plan);
                return NULL;
            }
            if (plan->num_pages >= cap) {
                size_t ncap = cap * 2;
                DecodedPage *np = (DecodedPage *)realloc(plan->pages, ncap * sizeof(DecodedPage));
                if (!np) { pq_stream_destroy(plan); return NULL; }
                memset(np + cap, 0, (ncap - cap) * sizeof(DecodedPage));
                plan->pages = np;
                cap = ncap;
            }
            plan->pages[plan->num_pages++].desc = desc;
            total_rows += desc.num_values;
            total_uncomp += desc.uncomp_size;
            if (desc.encoding == PQ_ENC_PLAIN) plain_bytes += desc.uncomp_size;
        } else {
            pq_stream_destroy(plan);
            return NULL;
        }
    }

    /* Use streaming path only when PLAIN pages dominate and total size warrants partitioning. */
    if (total_rows != expected_values || plan->num_pages < 2 || plain_bytes < (4 << 20) ||
        plain_bytes * 2 < total_uncomp) {
        pq_stream_destroy(plan);
        return NULL;
    }

    if (has_dict) {
        if (!pq_parse_dict_page(
                file_data, &dict_desc, compression,
                &plan->dict_owned, &plan->dict_ptrs, &plan->dict_lens, &plan->dict_count
            )) {
            pq_stream_destroy(plan);
            return NULL;
        }
    }

    /* Pre-decode the few RLE_DICT/PLAIN_DICT pages so we know their exact expanded byte sizes. */
    uint8_t *tmp_scratch = NULL;
    size_t tmp_cap = 0;
    int64_t total_est_bytes = 0;
    for (size_t i = 0; i < plan->num_pages; ++i) {
        DecodedPage *pg = &plan->pages[i];
        if (pg->desc.encoding == PQ_ENC_PLAIN) {
            pg->total_str_bytes = pg->desc.uncomp_size;
            total_est_bytes += pg->total_str_bytes;
            continue;
        }
        const uint8_t *src = file_data + pg->desc.data_offset;
        size_t comp_sz = (size_t)pg->desc.comp_size;
        size_t uncomp_sz = (size_t)pg->desc.uncomp_size;
        const uint8_t *raw = NULL;
        if (compression == PQ_COMP_UNCOMPRESSED) {
            if (comp_sz != uncomp_sz) { free(tmp_scratch); pq_stream_destroy(plan); return NULL; }
            raw = src;
        } else {
            if (uncomp_sz > tmp_cap) {
                tmp_cap = uncomp_sz;
                uint8_t *ns = (uint8_t *)realloc(tmp_scratch, tmp_cap ? tmp_cap : 1);
                if (!ns) { free(tmp_scratch); pq_stream_destroy(plan); return NULL; }
                tmp_scratch = ns;
            }
            if (!pq_snappy_decompress(src, comp_sz, tmp_scratch, uncomp_sz)) {
                free(tmp_scratch);
                pq_stream_destroy(plan);
                return NULL;
            }
            raw = tmp_scratch;
        }
        size_t rpos = 0;
        if (max_def_level == 1) {
            if (rpos + 4 > uncomp_sz) { free(tmp_scratch); pq_stream_destroy(plan); return NULL; }
            uint32_t def_len = rd_le32(raw + rpos);
            rpos += 4;
            if (def_len > uncomp_sz - rpos ||
                !pq_decode_def_levels(raw + rpos, def_len, pg->desc.num_values, &pg->valid, &pg->null_count)) {
                free(tmp_scratch);
                pq_stream_destroy(plan);
                return NULL;
            }
            rpos += def_len;
        }
        pg->non_null_count = pg->desc.num_values - pg->null_count;
        if (plan->dict_count == 0 && pg->non_null_count > 0) {
            free(tmp_scratch);
            pq_stream_destroy(plan);
            return NULL;
        }
        if (pg->non_null_count > 0) {
            if (rpos >= uncomp_sz) { free(tmp_scratch); pq_stream_destroy(plan); return NULL; }
            uint32_t bw = raw[rpos++];
            uint32_t *idxs = (uint32_t *)malloc((size_t)pg->non_null_count * sizeof(uint32_t));
            if (!idxs || !pq_decode_rle_u32(raw + rpos, uncomp_sz - rpos, bw, pg->non_null_count, idxs, plan->dict_count)) {
                free(idxs);
                free(tmp_scratch);
                pq_stream_destroy(plan);
                return NULL;
            }
            pg->dict_indices = idxs;
            int64_t tot = 0;
            for (int32_t j = 0; j < pg->non_null_count; ++j) tot += plan->dict_lens[idxs[j]];
            pg->total_str_bytes = tot;
        }
        total_est_bytes += pg->total_str_bytes;
    }
    free(tmp_scratch);

    /* Partition pages into K <= max_parts contiguous byte-balanced partitions. */
    int32_t k_target = (size_t)max_parts > plan->num_pages ? (int32_t)plan->num_pages : max_parts;
    plan->parts = (StreamPart *)calloc((size_t)k_target, sizeof(StreamPart));
    if (!plan->parts) { pq_stream_destroy(plan); return NULL; }

    int32_t p_idx = 0;
    size_t cur_pg = 0;
    int64_t rem_bytes = total_est_bytes;
    while (cur_pg < plan->num_pages && p_idx < k_target) {
        int32_t rem_parts = k_target - p_idx;
        int64_t target = (rem_bytes + rem_parts - 1) / rem_parts;
        size_t start_pg = cur_pg;
        int64_t part_rows = 0, part_bytes = 0;
        while (cur_pg < plan->num_pages) {
            size_t left_pages = plan->num_pages - cur_pg;
            if (part_rows > 0 && (rem_parts == 1 ? false : (part_bytes >= target || (int64_t)left_pages < rem_parts))) {
                break;
            }
            part_rows += plan->pages[cur_pg].desc.num_values;
            part_bytes += plan->pages[cur_pg].total_str_bytes;
            ++cur_pg;
            if (rem_parts > 1 && part_bytes >= target) break;
        }
        plan->parts[p_idx].page_start = start_pg;
        plan->parts[p_idx].page_end = cur_pg;
        plan->parts[p_idx].num_rows = part_rows;
        plan->parts[p_idx].max_bytes = part_bytes;
        rem_bytes -= part_bytes;
        ++p_idx;
    }
    if (cur_pg < plan->num_pages && p_idx > 0) {
        StreamPart *last = &plan->parts[p_idx - 1];
        while (cur_pg < plan->num_pages) {
            last->num_rows += plan->pages[cur_pg].desc.num_values;
            last->max_bytes += plan->pages[cur_pg].total_str_bytes;
            ++cur_pg;
        }
        last->page_end = cur_pg;
    }
    plan->num_parts = p_idx;
    return plan;
}

HALO_EXPORT int32_t pq_stream_num_parts(void *h) { return ((ParquetStreamPlan *)h)->num_parts; }
HALO_EXPORT int64_t pq_stream_part_rows(void *h, int32_t p) { return ((ParquetStreamPlan *)h)->parts[p].num_rows; }
HALO_EXPORT int64_t pq_stream_part_max_bytes(void *h, int32_t p) { return ((ParquetStreamPlan *)h)->parts[p].max_bytes; }


bool pq_parse_dict_page(
    const uint8_t *file_data,
    const PageDesc *dict_desc,
    int compression,
    uint8_t **out_owned,
    const uint8_t ***out_ptrs,
    uint32_t **out_lens,
    uint32_t *out_count
) {
    const uint8_t *dsrc = file_data + dict_desc->data_offset;
    size_t dcomp = (size_t)dict_desc->comp_size;
    size_t duncomp = (size_t)dict_desc->uncomp_size;
    const uint8_t *draw = NULL;
    if (compression == PQ_COMP_UNCOMPRESSED) {
        if (dcomp != duncomp) return false;
        draw = dsrc;
    } else {
        uint8_t *owned = (uint8_t *)malloc(duncomp ? duncomp : 1);
        if (!owned || !pq_snappy_decompress(dsrc, dcomp, owned, duncomp)) {
            free(owned);
            return false;
        }
        *out_owned = owned;
        draw = owned;
    }
    uint32_t dcnt = (uint32_t)dict_desc->num_values;
    const uint8_t **ptrs = (const uint8_t **)malloc((dcnt ? dcnt : 1) * sizeof(uint8_t *));
    uint32_t *lens = (uint32_t *)malloc((dcnt ? dcnt : 1) * sizeof(uint32_t));
    if (!ptrs || !lens) {
        free(ptrs);
        free(lens);
        return false;
    }
    const uint8_t *p = draw;
    const uint8_t *pend = draw + duncomp;
    for (uint32_t i = 0; i < dcnt; ++i) {
        if ((size_t)(pend - p) < 4) { free(ptrs); free(lens); return false; }
        uint32_t slen = rd_le32(p);
        p += 4;
        if (slen > (size_t)(pend - p)) { free(ptrs); free(lens); return false; }
        ptrs[i] = p;
        lens[i] = slen;
        p += slen;
    }
    *out_ptrs = ptrs;
    *out_lens = lens;
    *out_count = dcnt;
    return true;
}

typedef struct {
    const uint8_t *file_data;
    int max_def_level;
    int compression;
    ParquetColResult *res;
    _Atomic int64_t next_page;
    _Atomic int failed;
} PqDecodeCtx;

static void pq_decode_worker(int32_t tid, void *arg) {
    (void)tid;
    PqDecodeCtx *ctx = (PqDecodeCtx *)arg;
    ParquetColResult *res = ctx->res;
    while (!atomic_load_explicit(&ctx->failed, memory_order_relaxed)) {
        int64_t pi = atomic_fetch_add_explicit(&ctx->next_page, 1, memory_order_relaxed);
        if (pi >= (int64_t)res->num_pages) break;
        DecodedPage *pg = &res->pages[pi];
        const uint8_t *src = ctx->file_data + pg->desc.data_offset;
        size_t comp_sz = (size_t)pg->desc.comp_size;
        size_t uncomp_sz = (size_t)pg->desc.uncomp_size;
        const uint8_t *raw = NULL;

        if (ctx->compression == PQ_COMP_UNCOMPRESSED) {
            if (comp_sz != uncomp_sz) { atomic_store(&ctx->failed, 1); return; }
            raw = src;
        } else {
            uint8_t *buf = res->page_slab + pg->slab_offset;
            if (!pq_snappy_decompress(src, comp_sz, buf, uncomp_sz)) {
                atomic_store(&ctx->failed, 1);
                return;
            }
            raw = buf;
        }

        size_t pos = 0;
        if (ctx->max_def_level == 1) {
            if (pos + 4 > uncomp_sz) { atomic_store(&ctx->failed, 1); return; }
            uint32_t def_len = rd_le32(raw + pos);
            pos += 4;
            if (def_len > uncomp_sz - pos) { atomic_store(&ctx->failed, 1); return; }
            if (!pq_decode_def_levels(raw + pos, def_len, pg->desc.num_values, &pg->valid, &pg->null_count)) {
                atomic_store(&ctx->failed, 1);
                return;
            }
            pos += def_len;
        }
        pg->non_null_count = pg->desc.num_values - pg->null_count;

        if (pg->desc.encoding == PQ_ENC_PLAIN) {
            pg->payload = raw + pos;
            pg->payload_len = uncomp_sz - pos;
            const uint8_t *p = pg->payload;
            const uint8_t *pend = p + pg->payload_len;
            int64_t tot = 0;
            for (int32_t i = 0; i < pg->non_null_count; ++i) {
                if ((size_t)(pend - p) < 4) { atomic_store(&ctx->failed, 1); return; }
                uint32_t slen = rd_le32(p);
                p += 4;
                if (slen > (size_t)(pend - p)) { atomic_store(&ctx->failed, 1); return; }
                tot += slen;
                p += slen;
            }
            pg->total_str_bytes = tot;
        } else if (pg->desc.encoding == PQ_ENC_RLE_DICT || pg->desc.encoding == PQ_ENC_PLAIN_DICT) {
            if (res->dict_count == 0 && pg->non_null_count > 0) { atomic_store(&ctx->failed, 1); return; }
            if (pg->non_null_count > 0) {
                if (pos >= uncomp_sz) { atomic_store(&ctx->failed, 1); return; }
                uint32_t bw = raw[pos++];
                uint32_t *idxs = (uint32_t *)malloc((size_t)pg->non_null_count * sizeof(uint32_t));
                if (!idxs || !pq_decode_rle_u32(raw + pos, uncomp_sz - pos, bw, pg->non_null_count, idxs, res->dict_count)) {
                    free(idxs);
                    atomic_store(&ctx->failed, 1);
                    return;
                }
                pg->dict_indices = idxs;
                int64_t tot = 0;
                for (int32_t i = 0; i < pg->non_null_count; ++i) tot += res->dict_lens[idxs[i]];
                pg->total_str_bytes = tot;
            }
        } else {
            atomic_store(&ctx->failed, 1);
            return;
        }
    }
}

HALO_EXPORT void pq_col_destroy(void *handle) {
    if (!handle) return;
    ParquetColResult *res = (ParquetColResult *)handle;
    for (size_t i = 0; i < res->num_pages; ++i) {
        free(res->pages[i].valid);
        free(res->pages[i].dict_indices);
    }
    free(res->pages);
    free(res->page_slab);
    free(res->dict_owned);
    free(res->dict_ptrs);
    free(res->dict_lens);
    free(res);
}

HALO_EXPORT void *parquet_decode_string_chunk(
    const uint8_t *file_data,
    size_t file_size,
    int64_t chunk_start,
    int64_t chunk_end,
    int64_t expected_values,
    int max_def_level,
    int compression,
    int32_t num_threads
) {
    if (!file_data || chunk_start < 0 || chunk_end < chunk_start || (size_t)chunk_end > file_size ||
        expected_values < 0 || (max_def_level != 0 && max_def_level != 1) ||
        (compression != PQ_COMP_UNCOMPRESSED && compression != PQ_COMP_SNAPPY)) {
        return NULL;
    }
    ParquetColResult *res = (ParquetColResult *)calloc(1, sizeof(ParquetColResult));
    if (!res) return NULL;

    size_t pos = (size_t)chunk_start;
    size_t end = (size_t)chunk_end;
    bool has_dict = false;
    PageDesc dict_desc;
    size_t cap = 64;
    res->pages = (DecodedPage *)calloc(cap, sizeof(DecodedPage));
    if (!res->pages) { pq_col_destroy(res); return NULL; }

    while (pos < end) {
        PageDesc desc;
        if (!pq_parse_page_header(file_data, end, &pos, &desc)) { pq_col_destroy(res); return NULL; }
        if ((size_t)desc.comp_size > end - pos) { pq_col_destroy(res); return NULL; }
        pos += (size_t)desc.comp_size;
        if (desc.page_type == PQ_PAGE_DICT) {
            if (has_dict || (desc.encoding != PQ_ENC_PLAIN && desc.encoding != PQ_ENC_PLAIN_DICT)) {
                pq_col_destroy(res);
                return NULL;
            }
            dict_desc = desc;
            has_dict = true;
        } else if (desc.page_type == PQ_PAGE_DATA) {
            if (max_def_level == 1 && desc.def_encoding != PQ_ENC_RLE) { pq_col_destroy(res); return NULL; }
            if (desc.encoding != PQ_ENC_PLAIN && desc.encoding != PQ_ENC_RLE_DICT &&
                desc.encoding != PQ_ENC_PLAIN_DICT) {
                pq_col_destroy(res);
                return NULL;
            }
            if (res->num_pages >= cap) {
                size_t ncap = cap * 2;
                DecodedPage *np = (DecodedPage *)realloc(res->pages, ncap * sizeof(DecodedPage));
                if (!np) { pq_col_destroy(res); return NULL; }
                memset(np + cap, 0, (ncap - cap) * sizeof(DecodedPage));
                res->pages = np;
                cap = ncap;
            }
            res->pages[res->num_pages++].desc = desc;
        } else {
            pq_col_destroy(res);
            return NULL;
        }
    }

    if (has_dict) {
        if (!pq_parse_dict_page(
                file_data, &dict_desc, compression,
                &res->dict_owned, &res->dict_ptrs, &res->dict_lens, &res->dict_count
            )) {
            pq_col_destroy(res);
            return NULL;
        }
    }

    int32_t nt = num_threads < 1 ? 1 : ((size_t)num_threads > res->num_pages ? (int32_t)res->num_pages : num_threads);
    if (res->num_pages > 0) {
        if (compression == PQ_COMP_SNAPPY) {
            size_t slab_total = 0;
            for (size_t i = 0; i < res->num_pages; ++i) {
                res->pages[i].slab_offset = slab_total;
                size_t sz = (size_t)res->pages[i].desc.uncomp_size;
                slab_total += (sz + 63u) & ~(size_t)63u;
            }
            res->page_slab_len = slab_total ? slab_total : 1;
            res->page_slab = (uint8_t *)malloc(res->page_slab_len);
            if (!res->page_slab) { pq_col_destroy(res); return NULL; }
            hint_hugepage(res->page_slab, res->page_slab_len);
        }
        PqDecodeCtx ctx = {file_data, max_def_level, compression, res, 0, 0};
        atomic_init(&ctx.next_page, 0);
        atomic_init(&ctx.failed, 0);
        run_parallel(nt, pq_decode_worker, &ctx);
        if (atomic_load(&ctx.failed) != 0) { pq_col_destroy(res); return NULL; }
    }

    int64_t rcur = 0, bcur = 0, ntot = 0;
    for (size_t i = 0; i < res->num_pages; ++i) {
        res->pages[i].row_start = rcur;
        res->pages[i].byte_start = bcur;
        rcur += res->pages[i].desc.num_values;
        bcur += res->pages[i].total_str_bytes;
        ntot += res->pages[i].null_count;
    }
    if (rcur != expected_values) { pq_col_destroy(res); return NULL; }
    res->num_values = rcur;
    res->total_bytes = bcur;
    res->total_nulls = ntot;
    return res;
}

HALO_EXPORT int64_t pq_col_num_values(void *h) { return ((ParquetColResult *)h)->num_values; }
HALO_EXPORT int64_t pq_col_total_bytes(void *h) { return ((ParquetColResult *)h)->total_bytes; }
HALO_EXPORT int64_t pq_col_null_count(void *h) { return ((ParquetColResult *)h)->total_nulls; }

typedef struct {
    ParquetColResult *res;
    void *out_offsets;
    int offsets_is_i64;
    uint8_t *out_data;
    _Atomic int64_t next_page;
} PqMatCtx;

static void pq_mat_worker(int32_t tid, void *arg) {
    (void)tid;
    PqMatCtx *ctx = (PqMatCtx *)arg;
    ParquetColResult *res = ctx->res;
    while (true) {
        int64_t pi = atomic_fetch_add_explicit(&ctx->next_page, 1, memory_order_relaxed);
        if (pi >= (int64_t)res->num_pages) break;
        DecodedPage *pg = &res->pages[pi];
        int64_t r0 = pg->row_start;
        int64_t bcur = pg->byte_start;
        int32_t nv = pg->desc.num_values;
        const uint8_t *valid = pg->valid;

        if (pg->desc.encoding == PQ_ENC_PLAIN) {
            const uint8_t *p = pg->payload;
            if (!ctx->offsets_is_i64) {
                int32_t *offs = (int32_t *)ctx->out_offsets;
                for (int32_t i = 0; i < nv; ++i) {
                    offs[r0 + i] = (int32_t)bcur;
                    if (!valid || valid[i]) {
                        uint32_t slen = rd_le32(p);
                        p += 4;
                        if (slen) memcpy(ctx->out_data + bcur, p, slen);
                        p += slen;
                        bcur += slen;
                    }
                }
            } else {
                int64_t *offs = (int64_t *)ctx->out_offsets;
                for (int32_t i = 0; i < nv; ++i) {
                    offs[r0 + i] = bcur;
                    if (!valid || valid[i]) {
                        uint32_t slen = rd_le32(p);
                        p += 4;
                        if (slen) memcpy(ctx->out_data + bcur, p, slen);
                        p += slen;
                        bcur += slen;
                    }
                }
            }
        } else {
            const uint32_t *idxs = pg->dict_indices;
            int32_t di = 0;
            if (!ctx->offsets_is_i64) {
                int32_t *offs = (int32_t *)ctx->out_offsets;
                for (int32_t i = 0; i < nv; ++i) {
                    offs[r0 + i] = (int32_t)bcur;
                    if (!valid || valid[i]) {
                        uint32_t idx = idxs[di++];
                        uint32_t slen = res->dict_lens[idx];
                        if (slen) memcpy(ctx->out_data + bcur, res->dict_ptrs[idx], slen);
                        bcur += slen;
                    }
                }
            } else {
                int64_t *offs = (int64_t *)ctx->out_offsets;
                for (int32_t i = 0; i < nv; ++i) {
                    offs[r0 + i] = bcur;
                    if (!valid || valid[i]) {
                        uint32_t idx = idxs[di++];
                        uint32_t slen = res->dict_lens[idx];
                        if (slen) memcpy(ctx->out_data + bcur, res->dict_ptrs[idx], slen);
                        bcur += slen;
                    }
                }
            }
        }
        free(pg->dict_indices);
        pg->dict_indices = NULL;
    }
}

HALO_EXPORT void pq_col_materialize(
    void *handle,
    void *out_offsets,
    int offsets_is_i64,
    uint8_t *out_data,
    uint8_t *out_validity,
    int32_t num_threads
) {
    ParquetColResult *res = (ParquetColResult *)handle;
    hint_hugepage(out_data, (size_t)res->total_bytes);
    if (res->num_pages > 0) {
        int32_t nt = num_threads < 1 ? 1 : ((size_t)num_threads > res->num_pages ? (int32_t)res->num_pages : num_threads);
        PqMatCtx ctx = {res, out_offsets, offsets_is_i64, out_data, 0};
        atomic_init(&ctx.next_page, 0);
        run_parallel(nt, pq_mat_worker, &ctx);
    }
    if (offsets_is_i64) {
        ((int64_t *)out_offsets)[res->num_values] = res->total_bytes;
    } else {
        ((int32_t *)out_offsets)[res->num_values] = (int32_t)res->total_bytes;
    }
    if (out_validity && res->total_nulls > 0) {
        size_t nbytes = ((size_t)res->num_values + 7u) >> 3;
        memset(out_validity, 0xFF, nbytes);
        for (size_t pi = 0; pi < res->num_pages; ++pi) {
            DecodedPage *pg = &res->pages[pi];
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
}


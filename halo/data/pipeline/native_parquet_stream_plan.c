/* Streaming Parquet partition planner & cleanup (-O0). */
#include "native_parquet_internal.h"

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


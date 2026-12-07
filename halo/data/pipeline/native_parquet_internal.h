/* Internal shared declarations for split C11 Parquet string column decoders. */
#pragma once

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif

#ifndef HALO_COMMON_DEFS
#define HALO_COMMON_DEFS
#if defined(__GNUC__) || defined(__clang__)
#define HALO_EXPORT __attribute__((visibility("default")))
#else
#define HALO_EXPORT
#endif

static inline void hint_hugepage(void *ptr, size_t len) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (ptr && len >= (2u << 20)) {
        uintptr_t p = ((uintptr_t)ptr + 4095u) & ~(uintptr_t)4095u;
        uintptr_t end = (uintptr_t)ptr + len;
        if (end > p) madvise((void *)p, end - p, MADV_HUGEPAGE);
    }
#else
    (void)ptr;
    (void)len;
#endif
}

typedef void (*WorkerFn)(int32_t tid, void *ctx);
void run_parallel(int32_t nthreads, WorkerFn fn, void *ctx);
#endif

#define PQ_COMP_UNCOMPRESSED 0
#define PQ_COMP_SNAPPY 1

#define PQ_PAGE_DATA 0
#define PQ_PAGE_DICT 2

#define PQ_ENC_PLAIN 0
#define PQ_ENC_PLAIN_DICT 2
#define PQ_ENC_RLE 3
#define PQ_ENC_RLE_DICT 8

static inline uint32_t rd_le32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline uint16_t rd_le16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static inline bool rd_varint(const uint8_t *buf, size_t end, size_t *pos, uint64_t *out) {
    uint64_t v = 0;
    unsigned shift = 0;
    while (*pos < end && shift < 64) {
        uint8_t b = buf[(*pos)++];
        v |= (uint64_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) {
            *out = v;
            return true;
        }
        shift += 7;
    }
    return false;
}

static inline int64_t zigzag_i64(uint64_t n) {
    return (int64_t)((n >> 1) ^ (uint64_t)(-(int64_t)(n & 1u)));
}

typedef struct {
    int32_t page_type;
    int32_t uncomp_size;
    int32_t comp_size;
    int32_t num_values;
    int32_t encoding;
    int32_t def_encoding;
    size_t data_offset;
} PageDesc;

typedef struct {
    PageDesc desc;
    size_t slab_offset;
    const uint8_t *payload;
    size_t payload_len;
    uint8_t *valid;
    uint32_t *dict_indices;
    int32_t null_count;
    int32_t non_null_count;
    int64_t total_str_bytes;
    int64_t row_start;
    int64_t byte_start;
} DecodedPage;

typedef struct {
    uint8_t *page_slab;
    size_t page_slab_len;
    uint8_t *dict_owned;
    const uint8_t **dict_ptrs;
    uint32_t *dict_lens;
    uint32_t dict_count;
    DecodedPage *pages;
    size_t num_pages;
    int64_t num_values;
    int64_t total_bytes;
    int64_t total_nulls;
} ParquetColResult;

typedef struct {
    size_t page_start;
    size_t page_end;
    int64_t num_rows;
    int64_t max_bytes;
    int64_t actual_bytes;
    int64_t null_count;
} StreamPart;

typedef struct {
    const uint8_t *file_data;
    int max_def_level;
    int compression;
    uint8_t *dict_owned;
    const uint8_t **dict_ptrs;
    uint32_t *dict_lens;
    uint32_t dict_count;
    DecodedPage *pages;
    size_t num_pages;
    StreamPart *parts;
    int32_t num_parts;
} ParquetStreamPlan;

bool pq_parse_page_header(const uint8_t *buf, size_t end, size_t *pos, PageDesc *out);
bool pq_snappy_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_len);
bool pq_decode_rle_u32(
    const uint8_t *src, size_t src_len, uint32_t bit_width, int32_t num_values, uint32_t *out, uint32_t max_val
);
bool pq_decode_def_levels(
    const uint8_t *buf, size_t len, int32_t count, uint8_t **out_valid, int32_t *out_nulls
);
bool pq_parse_dict_page(
    const uint8_t *file_data,
    const PageDesc *dict_desc,
    int compression,
    uint8_t **out_owned,
    const uint8_t ***out_ptrs,
    uint32_t **out_lens,
    uint32_t *out_count
);

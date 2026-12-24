// The public buffer API would duplicate multi-GiB KV state. Drive the
// pinned sequence serializer through bounded, synchronous host chunks.
#include "mference_mtp.h"
#include "llama-context.h"
#include "llama-io.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

extern "C" mference_context_usage mference_context_measure(llama_context * ctx) {
    mference_context_usage usage {};
    if (!ctx) { return usage; }
    try {
        for (const auto & part : ctx->memory_breakdown()) {
            usage.state   += part.second.context;
            usage.compute += part.second.compute;
        }
    } catch (...) { return {}; }
    return usage;
}

struct mference_sequence_stream final : llama_io_write_i, llama_io_read_i {
    std::vector<uint8_t> buffer;
    size_t count = 0, cursor = 0, limit = 0;
    mference_state_chunk callback;
    void * user;

    mference_sequence_stream(mference_state_chunk fn, void * data)
        : buffer(1 << 20), callback(fn), user(data) {}

    size_t n_bytes() override { return count; }

    void flush() {
        if (cursor && callback(user, buffer.data(), cursor) != cursor) {
            throw std::runtime_error("checkpoint write failed");
        }
        cursor = 0;
    }
    void write(const void * src, size_t size) override {
        append(src, nullptr, 0, size);
    }
    void write_tensor(ggml_tensor * t, size_t offset, size_t size) override {
        append(nullptr, t, offset, size);
    }
    void append(const void * src, ggml_tensor * t, size_t offset, size_t size) {
        while (size) {
            const size_t n = std::min(size, buffer.size() - cursor);
            if (t) {
                ggml_backend_tensor_get(t, buffer.data() + cursor, offset, n);
            } else {
                std::memcpy(buffer.data() + cursor, static_cast<const uint8_t *>(src) + offset, n);
            }
            offset += n;
            count += n;
            cursor += n;
            size -= n;
            if (cursor == buffer.size()) { flush(); }
        }
    }
    void read(void * dst, size_t size) override {
        consume(dst, nullptr, 0, size);
    }
    void read_tensor(ggml_tensor * t, size_t offset, size_t size) override {
        consume(nullptr, t, offset, size);
    }
    void refill() {
        cursor = 0;
        limit = callback(user, buffer.data(), buffer.size());
        if (!limit || limit > buffer.size()) { throw std::runtime_error("checkpoint read failed"); }
    }
    void consume(void * dst, ggml_tensor * t, size_t offset, size_t size) {
        while (size) {
            if (cursor == limit) { refill(); }
            const size_t n = std::min(size, limit - cursor);
            if (t) {
                ggml_backend_tensor_set(t, buffer.data() + cursor, offset, n);
            } else {
                std::memcpy(static_cast<uint8_t *>(dst) + offset, buffer.data() + cursor, n);
            }
            offset += n;
            count += n;
            cursor += n;
            size -= n;
        }
    }
    size_t transfer(llama_context * ctx, bool restore) {
        llama_synchronize(ctx);
        if (restore) {
            // A different document or key will reject the first chunk.
            // Keep a live prefix usable until the callback accepts it.
            refill();
            auto * memory = llama_get_memory(ctx);
            if (memory && llama_memory_seq_pos_max(memory, 0) >= 0) {
                llama_memory_clear(memory, true);
            }
            ctx->state_seq_read_data(*this, 0, 0);
            return cursor == limit ? count : 0;
        }
        ctx->state_seq_write_data(*this, 0, 0);
        flush();
        return count;
    }
};

extern "C" size_t mference_stream_sequence(llama_context * ctx, bool restore, mference_state_chunk fn, void * user) {
    if (!ctx || !fn) { return 0; }
    try {
        mference_sequence_stream stream(fn, user);
        return stream.transfer(ctx, restore);
    } catch (...) {
        return 0;
    }
}

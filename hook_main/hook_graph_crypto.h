#ifndef HOOK_GRAPH_CRYPTO_H
#define HOOK_GRAPH_CRYPTO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hook_graph_crypto_resource_s {
    uint64_t allocation;
    size_t allocation_bytes;
    uint64_t nonce_in;
    uint64_t tag_in;
    uint64_t nonce_out;
    uint64_t tag_out;
    uint64_t scratch_a;
    uint64_t scratch_b;
    size_t scratch_bytes;
} hook_graph_crypto_resource_t;

int hook_graph_crypto_resource_init(hook_graph_crypto_resource_t* resource,
                                    uint64_t bytes);
void hook_graph_crypto_resource_destroy(hook_graph_crypto_resource_t* resource);

int hook_graph_crypto_add_decrypt(
    void* graph, void* pre_host_node, void* ciphertext_copy_node,
    hook_graph_crypto_resource_t* resource, uint64_t data,
    uint64_t bytes, const void* host_nonce, const void* host_tag,
    uint64_t device_ok, void** tail_node);

int hook_graph_crypto_add_encrypt(
    void* graph, void* dependency,
    hook_graph_crypto_resource_t* resource, uint64_t data,
    uint64_t bytes, const void* host_nonce, void** tail_node);

int hook_graph_crypto_add_condition_gate(
    void* graph, void* const* dependencies, size_t dependency_count,
    uint64_t device_ok, uint32_t ok_count, uint64_t conditional_handle,
    void** gate_node);

#ifdef __cplusplus
}
#endif

#endif

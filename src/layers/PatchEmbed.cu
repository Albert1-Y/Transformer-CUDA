#include "../../include/layers/PatchEmbed.h"

PatchEmbed::PatchEmbed(int img_size, int patch_size, int embed_dim)
    : img_size(img_size), patch_size(patch_size), embed_dim(embed_dim),
      num_patches((img_size / patch_size) * (img_size / patch_size)),
      proj(patch_size * patch_size, embed_dim) {}

Tensor PatchEmbed::forward(const Tensor& input) {
    int batch_size = input.shape[0];

    int patch_h = img_size / patch_size;
    int patch_w = img_size / patch_size;
    int num_patches = patch_h * patch_w;

    std::vector<float> h_input = input.toVector();
    std::vector<float> h_patches(batch_size * num_patches * patch_size * patch_size);

    for (int b = 0; b < batch_size; b++) {
        for (int i = 0; i < patch_h; i++) {
            for (int j = 0; j < patch_w; j++) {
                for (int pi = 0; pi < patch_size; pi++) {
                    for (int pj = 0; pj < patch_size; pj++) {
                        int src_row = i * patch_size + pi;
                        int src_col = j * patch_size + pj;
                        int src_idx = b * img_size * img_size + src_row * img_size + src_col;
                        int dst_idx = b * num_patches * patch_size * patch_size
                                    + (i * patch_w + j) * patch_size * patch_size
                                    + pi * patch_size + pj;
                        h_patches[dst_idx] = h_input[src_idx];
                    }
                }
            }
        }
    }

    Tensor patches({batch_size * num_patches, patch_size * patch_size});
    patches.copyFromHost(h_patches.data());

    Tensor embedded = proj.forward(patches);

    embedded.reshape({batch_size, num_patches, embed_dim});
    return embedded;
}

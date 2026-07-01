#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include "../include/dataset/MNISTLoader.h"
#include "../include/encoder/TransformerEncoder.h"
#include "../include/layers/Classifier.h"
#include "../include/loss/CrossEntropy.h"

int main(int argc, char* argv[]) {
    std::string data_dir = "datasets";
    bool batched = true;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--online" || arg == "-o") {
            batched = false;
        } else if (arg == "--batched" || arg == "-b") {
            batched = true;
        } else if (data_dir == "datasets") {
            data_dir = arg;
        }
    }

    MNISTLoader train_loader, test_loader;

    if (!train_loader.load(data_dir + "/train-images-idx3-ubyte",
                           data_dir + "/train-labels-idx1-ubyte")) {
        std::cerr << "Error loading MNIST training data" << std::endl;
        return 1;
    }
    if (!test_loader.load(data_dir + "/t10k-images-idx3-ubyte",
                          data_dir + "/t10k-labels-idx1-ubyte")) {
        std::cerr << "Error loading MNIST test data" << std::endl;
        return 1;
    }

    const int IMG_SIZE = 28;
    const int PATCH_SIZE = 7;
    const int D_MODEL = 64;
    const int NUM_HEADS = 4;
    const int D_FF = 256;
    const int NUM_LAYERS = 2;
    const int NUM_CLASSES = 10;
    const int MAX_LEN = (IMG_SIZE / PATCH_SIZE) * (IMG_SIZE / PATCH_SIZE);
    const int EPOCHS = 10;
    const float LR = 0.01f;
    const int BATCH_SIZE = batched ? 32 : 1;

    TransformerEncoder encoder(NUM_LAYERS, D_MODEL, NUM_HEADS, D_FF,
                                IMG_SIZE, PATCH_SIZE, MAX_LEN);
    Classifier classifier(D_MODEL, NUM_CLASSES);
    CrossEntropyLoss criterion;

    const auto& train_imgs = train_loader.getImages();
    const auto& train_lbls = train_loader.getLabels();
    const auto& test_imgs = test_loader.getImages();
    const auto& test_lbls = test_loader.getLabels();

    int num_train = train_loader.getNumSamples();
    int num_test = test_loader.getNumSamples();
    int num_batches = (num_train + BATCH_SIZE - 1) / BATCH_SIZE;

    std::cout << "Transformer Encoder - MNIST Classification" << std::endl;
    std::cout << "Train samples: " << num_train << std::endl;
    std::cout << "Test samples: " << num_test << std::endl;
    std::cout << "d_model=" << D_MODEL << " heads=" << NUM_HEADS
              << " layers=" << NUM_LAYERS << " d_ff=" << D_FF << std::endl;
    std::cout << "Patches: " << MAX_LEN << " (" << PATCH_SIZE << "x" << PATCH_SIZE << ")" << std::endl;
    std::cout << "Mode: " << (batched ? "batched" : "online")
              << " (" << num_batches << " batches x " << BATCH_SIZE << "/epoch)" << std::endl;

    std::cout << "Starting training..." << std::endl;

    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        float total_loss = 0.0f;
        int correct = 0;

        for (int b = 0; b < num_batches; b++) {
            int start = b * BATCH_SIZE;
            int end = min(start + BATCH_SIZE, num_train);
            int current_batch = end - start;

            Tensor input({current_batch, IMG_SIZE, IMG_SIZE});
            std::vector<float> h_input(current_batch * IMG_SIZE * IMG_SIZE);
            std::vector<int> targets(current_batch);

            for (int j = 0; j < current_batch; j++) {
                int idx = start + j;
                for (int p = 0; p < IMG_SIZE * IMG_SIZE; p++) {
                    h_input[j * IMG_SIZE * IMG_SIZE + p] = train_imgs[idx * IMG_SIZE * IMG_SIZE + p];
                }
                targets[j] = train_lbls[idx];
            }
            input.copyFromHost(h_input.data());

            Tensor enc_out = encoder.forward(input);
            Tensor probs = classifier.forward(enc_out);
            float loss = criterion.forward(probs, targets);
            total_loss += loss;

            std::vector<float> h_probs = probs.toVector();
            for (int j = 0; j < current_batch; j++) {
                int pred = 0;
                float max_prob = h_probs[j * NUM_CLASSES];
                for (int c = 1; c < NUM_CLASSES; c++) {
                    if (h_probs[j * NUM_CLASSES + c] > max_prob) {
                        max_prob = h_probs[j * NUM_CLASSES + c];
                        pred = c;
                    }
                }
                if (pred == targets[j]) correct++;
            }

            Tensor grad = criterion.backward(probs, targets);
            Tensor clf_grad = classifier.backward(enc_out, grad, LR);
            encoder.backward(clf_grad, LR);

            if (num_batches >= 10 && (b + 1) % (num_batches / 10) == 0) {
                std::cout << "  Epoch " << (epoch + 1) << " [" << end << "/" << num_train << "]"
                          << " loss=" << total_loss / (b + 1) << std::endl;
            }
        }

        float acc_train = (float)correct / num_train;

        int test_correct = 0;
        int test_batches = (num_test + BATCH_SIZE - 1) / BATCH_SIZE;
        for (int b = 0; b < test_batches; b++) {
            int start = b * BATCH_SIZE;
            int end = min(start + BATCH_SIZE, num_test);
            int current_batch = end - start;

            Tensor input({current_batch, IMG_SIZE, IMG_SIZE});
            std::vector<float> h_input(current_batch * IMG_SIZE * IMG_SIZE);
            for (int j = 0; j < current_batch; j++) {
                int idx = start + j;
                for (int p = 0; p < IMG_SIZE * IMG_SIZE; p++) {
                    h_input[j * IMG_SIZE * IMG_SIZE + p] = test_imgs[idx * IMG_SIZE * IMG_SIZE + p];
                }
            }
            input.copyFromHost(h_input.data());

            Tensor enc_out = encoder.forward(input);
            Tensor probs = classifier.forward(enc_out);

            std::vector<float> h_probs = probs.toVector();
            for (int j = 0; j < current_batch; j++) {
                int pred = 0;
                for (int c = 1; c < NUM_CLASSES; c++) {
                    if (h_probs[j * NUM_CLASSES + c] > h_probs[j * NUM_CLASSES + pred]) pred = c;
                }
                if (pred == test_lbls[start + j]) test_correct++;
            }
        }
        float acc_test = (float)test_correct / num_test;

        std::cout << ">> Epoch " << (epoch + 1) << "/" << EPOCHS
                  << " avg_loss=" << total_loss / num_batches
                  << " train_acc=" << (acc_train * 100) << "%"
                  << " test_acc=" << (acc_test * 100) << "%" << std::endl;
    }

    std::cout << "Done!" << std::endl;
    return 0;
}

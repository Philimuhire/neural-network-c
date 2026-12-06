#include <string.h>

#include "gradcheck.h"
#include "nn.h"
#include "rng.h"
#include "test.h"

#define MAX_SAMPLES 4
#define MAX_WIDTH 8
#define GRADCHECK_TOLERANCE 1e-7
#define HAND_TOLERANCE 1e-14

static void test_backward_by_hand(void)
{
    const size_t sizes[] = {2, 2, 1};
    const Activation acts[] = {ACT_RELU, ACT_LINEAR};
    Network net;
    CHECK(nn_create(&net, sizes, acts, 2, 1u) == NN_OK);
    memcpy(net.layers[0].W.data, (double[]){0.1, 0.2, 0.3, 0.4}, 4 * sizeof(double));
    memcpy(net.layers[0].b, (double[]){0.5, -0.5}, 2 * sizeof(double));
    memcpy(net.layers[1].W.data, (double[]){1.0, -2.0}, 2 * sizeof(double));
    memcpy(net.layers[1].b, (double[]){0.25}, sizeof(double));

    const double x[] = {1.0, 2.0};
    const double y[] = {0.0};
    nn_zero_grad(&net);
    nn_forward(&net, x);
    CHECK(nn_backward(&net, x, y, LOSS_MSE) == NN_OK);

    CHECK_NEAR(net.layers[1].delta[0], 0.1, HAND_TOLERANCE);
    CHECK_NEAR(net.layers[1].dW.data[0], 0.1, HAND_TOLERANCE);
    CHECK_NEAR(net.layers[1].dW.data[1], 0.06, HAND_TOLERANCE);
    CHECK_NEAR(net.layers[1].db[0], 0.1, HAND_TOLERANCE);

    CHECK_NEAR(net.layers[0].delta[0], 0.1, HAND_TOLERANCE);
    CHECK_NEAR(net.layers[0].delta[1], -0.2, HAND_TOLERANCE);
    const double expected_dW0[] = {0.1, 0.2, -0.2, -0.4};
    for (size_t k = 0; k < 4; k++) {
        CHECK_NEAR(net.layers[0].dW.data[k], expected_dW0[k], HAND_TOLERANCE);
    }
    CHECK_NEAR(net.layers[0].db[0], 0.1, HAND_TOLERANCE);
    CHECK_NEAR(net.layers[0].db[1], -0.2, HAND_TOLERANCE);

    nn_forward(&net, x);
    nn_backward(&net, x, y, LOSS_MSE);
    CHECK_NEAR(net.layers[0].dW.data[3], -0.8, HAND_TOLERANCE);

    nn_zero_grad(&net);
    CHECK(net.layers[0].dW.data[3] == 0.0 && net.layers[1].db[0] == 0.0);
    nn_free(&net);
}

static void test_backward_rejects_bad_pair(void)
{
    const size_t sizes[] = {2, 3, 2};
    const Activation acts[] = {ACT_TANH, ACT_SOFTMAX};
    Network net;
    CHECK(nn_create(&net, sizes, acts, 2, 1u) == NN_OK);
    const double x[] = {0.5, -0.5};
    const double y[] = {1.0, 0.0};
    nn_forward(&net, x);
    CHECK(nn_backward(&net, x, y, LOSS_MSE) == NN_ERR_INVALID);
    CHECK(nn_backward(&net, x, y, LOSS_BCE) == NN_ERR_INVALID);
    nn_free(&net);
}

static void make_targets(Loss loss, Rng *rng, double *targets, size_t num_samples, size_t out)
{
    for (size_t s = 0; s < num_samples; s++) {
        double *t = &targets[s * out];
        if (loss == LOSS_CCE) {
            for (size_t i = 0; i < out; i++) {
                t[i] = 0.0;
            }
            t[rng_next_u32(rng) % out] = 1.0;
        } else {
            for (size_t i = 0; i < out; i++) {
                double u = rng_uniform(rng);
                t[i] = loss == LOSS_BCE ? (u < 0.5 ? 0.0 : 1.0) : 2.0 * u - 1.0;
            }
        }
    }
}

static double smallest_relu_preactivation(Network *net, const double *inputs, size_t num_samples)
{
    double smallest = INFINITY;
    size_t in = nn_input_size(net);
    for (size_t s = 0; s < num_samples; s++) {
        nn_forward(net, &inputs[s * in]);
        for (size_t l = 0; l < net->num_layers; l++) {
            if (net->layers[l].act != ACT_RELU) {
                continue;
            }
            for (size_t i = 0; i < net->layers[l].out; i++) {
                smallest = fmin(smallest, fabs(net->layers[l].z[i]));
            }
        }
    }
    return smallest;
}

static void run_gradcheck(const char *name, const size_t *sizes, const Activation *acts,
                          size_t num_layers, Loss loss, uint64_t seed)
{
    Network net;
    CHECK(nn_create(&net, sizes, acts, num_layers, seed) == NN_OK);

    Rng rng;
    rng_seed(&rng, seed + 1000u);
    double inputs[MAX_SAMPLES * MAX_WIDTH];
    double targets[MAX_SAMPLES * MAX_WIDTH];
    size_t in = sizes[0], out = sizes[num_layers];
    for (size_t k = 0; k < MAX_SAMPLES * in; k++) {
        inputs[k] = rng_normal(&rng);
    }
    for (size_t l = 0; l < num_layers; l++) {
        for (size_t i = 0; i < net.layers[l].out; i++) {
            net.layers[l].b[i] = 0.1 * rng_normal(&rng);
        }
    }
    make_targets(loss, &rng, targets, MAX_SAMPLES, out);

    CHECK(smallest_relu_preactivation(&net, inputs, MAX_SAMPLES) > 1e-3);

    GradCheckResult r;
    CHECK(gradcheck(&net, loss, inputs, targets, MAX_SAMPLES, 1e-5, &r) == NN_OK);

    size_t expected_params = 0;
    for (size_t l = 0; l < num_layers; l++) {
        expected_params += sizes[l + 1] * (sizes[l] + 1);
    }
    CHECK(r.params_checked == expected_params);
    CHECK(r.max_error < GRADCHECK_TOLERANCE);
    printf("  gradcheck %-28s params=%3zu  max error=%.2e\n", name, r.params_checked,
           r.max_error);
    nn_free(&net);
}

static void test_gradcheck_all_pairs(void)
{
    run_gradcheck("tanh -> linear, MSE", (size_t[]){3, 5, 2},
                  (Activation[]){ACT_TANH, ACT_LINEAR}, 2, LOSS_MSE, 11u);
    run_gradcheck("sigmoid -> sigmoid, MSE", (size_t[]){2, 4, 1},
                  (Activation[]){ACT_SIGMOID, ACT_SIGMOID}, 2, LOSS_MSE, 12u);
    run_gradcheck("tanh -> sigmoid, BCE", (size_t[]){2, 6, 1},
                  (Activation[]){ACT_TANH, ACT_SIGMOID}, 2, LOSS_BCE, 13u);
    run_gradcheck("relu -> 3 sigmoid, BCE", (size_t[]){4, 5, 3},
                  (Activation[]){ACT_RELU, ACT_SIGMOID}, 2, LOSS_BCE, 14u);
    run_gradcheck("relu -> tanh -> softmax, CCE", (size_t[]){3, 6, 5, 4},
                  (Activation[]){ACT_RELU, ACT_TANH, ACT_SOFTMAX}, 3, LOSS_CCE, 15u);
    run_gradcheck("4 hidden layers, MSE", (size_t[]){2, 8, 6, 6, 4, 1},
                  (Activation[]){ACT_TANH, ACT_SIGMOID, ACT_RELU, ACT_TANH, ACT_LINEAR}, 5,
                  LOSS_MSE, 16u);
}

static void test_gradcheck_rejects_bad_arguments(void)
{
    const size_t sizes[] = {1, 1};
    const Activation acts[] = {ACT_LINEAR};
    Network net;
    CHECK(nn_create(&net, sizes, acts, 1, 1u) == NN_OK);
    double x[] = {1.0}, y[] = {1.0};
    GradCheckResult r;
    CHECK(gradcheck(&net, LOSS_MSE, x, y, 0, 1e-5, &r) == NN_ERR_INVALID);
    CHECK(gradcheck(&net, LOSS_MSE, x, y, 1, 0.0, &r) == NN_ERR_INVALID);
    CHECK(gradcheck(&net, LOSS_BCE, x, y, 1, 1e-5, &r) == NN_ERR_INVALID);
    nn_free(&net);
}

int main(void)
{
    test_backward_by_hand();
    test_backward_rejects_bad_pair();
    test_gradcheck_all_pairs();
    test_gradcheck_rejects_bad_arguments();
    return test_summary("backprop");
}

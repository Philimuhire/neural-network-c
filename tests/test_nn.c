#include <string.h>

#include "alloc.h"
#include "nn.h"
#include "test.h"

static void set_values(double *dst, const double *src, size_t n)
{
    memcpy(dst, src, n * sizeof *dst);
}

static Network make_hand_network(Activation output_act)
{
    const size_t sizes[] = {2, 2, 1};
    const Activation acts[] = {ACT_RELU, output_act};
    Network net;
    CHECK(nn_create(&net, sizes, acts, 2, 1u) == NN_OK);

    set_values(net.layers[0].W.data, (double[]){0.1, 0.2, 0.3, 0.4}, 4);
    set_values(net.layers[0].b, (double[]){0.5, -0.5}, 2);
    set_values(net.layers[1].W.data, (double[]){1.0, -2.0}, 2);
    set_values(net.layers[1].b, (double[]){0.25}, 1);
    return net;
}

static void test_forward_by_hand(void)
{
    Network net = make_hand_network(ACT_LINEAR);
    const double *out = nn_forward(&net, (double[]){1.0, 2.0});

    CHECK_NEAR(net.layers[0].z[0], 1.0, 1e-15);
    CHECK_NEAR(net.layers[0].z[1], 0.6, 1e-15);
    CHECK_NEAR(net.layers[0].a[0], 1.0, 1e-15);
    CHECK_NEAR(net.layers[0].a[1], 0.6, 1e-15);
    CHECK_NEAR(out[0], 0.05, 1e-15);
    CHECK(out == net.layers[1].a);
    nn_free(&net);
}

static void test_forward_relu_clamps_negative(void)
{
    Network net = make_hand_network(ACT_LINEAR);
    const double *out = nn_forward(&net, (double[]){-1.0, 0.0});

    CHECK_NEAR(net.layers[0].z[1], -0.8, 1e-15);
    CHECK_NEAR(net.layers[0].a[1], 0.0, 0.0);
    CHECK_NEAR(out[0], 0.65, 1e-15);
    nn_free(&net);
}

static void test_forward_sigmoid_output(void)
{
    Network net = make_hand_network(ACT_SIGMOID);
    const double *out = nn_forward(&net, (double[]){1.0, 2.0});
    CHECK_NEAR(out[0], 0.5124973964842103, 1e-15);
    nn_free(&net);
}

static void test_forward_softmax_output_is_distribution(void)
{
    const size_t sizes[] = {4, 8, 3};
    const Activation acts[] = {ACT_TANH, ACT_SOFTMAX};
    Network net;
    CHECK(nn_create(&net, sizes, acts, 2, 5u) == NN_OK);
    const double *out = nn_forward(&net, (double[]){0.3, -1.2, 2.0, 0.0});
    CHECK_NEAR(out[0] + out[1] + out[2], 1.0, 1e-15);
    nn_free(&net);
}

static void test_forward_large_inputs_stay_finite(void)
{
    const size_t sizes[] = {3, 5, 1};
    const Activation acts[] = {ACT_TANH, ACT_SIGMOID};
    Network net;
    CHECK(nn_create(&net, sizes, acts, 2, 9u) == NN_OK);
    const double *out = nn_forward(&net, (double[]){1e6, -1e6, 1e6});
    CHECK(isfinite(out[0]) && out[0] >= 0.0 && out[0] <= 1.0);
    nn_free(&net);
}

static void test_sizes_and_zero_biases(void)
{
    const size_t sizes[] = {3, 7, 4, 2};
    const Activation acts[] = {ACT_RELU, ACT_TANH, ACT_SOFTMAX};
    Network net;
    CHECK(nn_create(&net, sizes, acts, 3, 1u) == NN_OK);
    CHECK(net.num_layers == 3);
    CHECK(nn_input_size(&net) == 3);
    CHECK(nn_output_size(&net) == 2);
    for (size_t l = 0; l < 3; l++) {
        const Layer *layer = &net.layers[l];
        CHECK(layer->in == sizes[l] && layer->out == sizes[l + 1]);
        CHECK(layer->W.rows == layer->out && layer->W.cols == layer->in);
        for (size_t i = 0; i < layer->out; i++) {
            CHECK(layer->b[i] == 0.0);
        }
    }
    nn_free(&net);
}

static void test_same_seed_same_weights(void)
{
    const size_t sizes[] = {4, 6, 2};
    const Activation acts[] = {ACT_RELU, ACT_SIGMOID};
    Network a, b, c;
    CHECK(nn_create(&a, sizes, acts, 2, 42u) == NN_OK);
    CHECK(nn_create(&b, sizes, acts, 2, 42u) == NN_OK);
    CHECK(nn_create(&c, sizes, acts, 2, 43u) == NN_OK);
    for (size_t l = 0; l < 2; l++) {
        size_t n = a.layers[l].W.rows * a.layers[l].W.cols;
        CHECK(memcmp(a.layers[l].W.data, b.layers[l].W.data, n * sizeof(double)) == 0);
        CHECK(memcmp(a.layers[l].W.data, c.layers[l].W.data, n * sizeof(double)) != 0);
    }
    nn_free(&a);
    nn_free(&b);
    nn_free(&c);
}

static double weight_std(const Layer *layer)
{
    size_t n = layer->W.rows * layer->W.cols;
    double sum = 0.0, sum_sq = 0.0;
    for (size_t k = 0; k < n; k++) {
        sum += layer->W.data[k];
        sum_sq += layer->W.data[k] * layer->W.data[k];
    }
    double mean = sum / (double)n;
    return sqrt(sum_sq / (double)n - mean * mean);
}

static void test_init_scale(void)
{
    const size_t sizes[] = {500, 400, 300};
    const Activation acts[] = {ACT_RELU, ACT_TANH};
    Network net;
    CHECK(nn_create(&net, sizes, acts, 2, 3u) == NN_OK);
    CHECK_NEAR(weight_std(&net.layers[0]), sqrt(2.0 / 500.0), 0.02 * sqrt(2.0 / 500.0));
    CHECK_NEAR(weight_std(&net.layers[1]), sqrt(2.0 / 700.0), 0.02 * sqrt(2.0 / 700.0));
    nn_free(&net);
}

static void expect_invalid(const size_t *sizes, const Activation *acts, size_t num_layers)
{
    Network net;
    CHECK(nn_create(&net, sizes, acts, num_layers, 1u) == NN_ERR_INVALID);
    CHECK(net.layers == NULL && net.num_layers == 0);
    nn_free(&net);
}

static void test_invalid_configs(void)
{
    const size_t ok_sizes[] = {2, 3, 1};
    const Activation ok_acts[] = {ACT_RELU, ACT_SIGMOID};

    expect_invalid(ok_sizes, ok_acts, 0);
    expect_invalid(NULL, ok_acts, 2);
    expect_invalid(ok_sizes, NULL, 2);
    expect_invalid((size_t[]){0, 3, 1}, ok_acts, 2);
    expect_invalid((size_t[]){2, 0, 1}, ok_acts, 2);
    expect_invalid((size_t[]){2, 3, 0}, ok_acts, 2);
    expect_invalid(ok_sizes, (Activation[]){ACT_SOFTMAX, ACT_SIGMOID}, 2);
    expect_invalid(ok_sizes, (Activation[]){ACT_RELU, ACT_SOFTMAX}, 2);
    expect_invalid(ok_sizes, (Activation[]){ACT_RELU, (Activation)99}, 2);
}

static void test_allocation_failure_cleans_up(void)
{
    const size_t sizes[] = {3, 4, 4, 2};
    const Activation acts[] = {ACT_RELU, ACT_TANH, ACT_SOFTMAX};
    int failures_seen = 0;
    for (long n = 0; n < 20; n++) {
        Network net;
        nn_alloc_fail_after(n);
        NnStatus s = nn_create(&net, sizes, acts, 3, 1u);
        nn_alloc_fail_after(-1);
        if (s == NN_ERR_ALLOC) {
            failures_seen++;
            CHECK(net.layers == NULL && net.num_layers == 0);
        } else {
            CHECK(s == NN_OK);
        }
        nn_free(&net);
    }
    CHECK(failures_seen == 13);
}

int main(void)
{
    test_forward_by_hand();
    test_forward_relu_clamps_negative();
    test_forward_sigmoid_output();
    test_forward_softmax_output_is_distribution();
    test_forward_large_inputs_stay_finite();
    test_sizes_and_zero_biases();
    test_same_seed_same_weights();
    test_init_scale();
    test_invalid_configs();
    test_allocation_failure_cleans_up();
    return test_summary("nn");
}

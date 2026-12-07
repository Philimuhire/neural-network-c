#include "alloc.h"
#include "optimizer.h"
#include "test.h"

static Network make_scalar_net(void)
{
    Network net;
    CHECK(nn_create(&net, (size_t[]){1, 1}, (Activation[]){ACT_LINEAR}, 1, 1u) == NN_OK);
    return net;
}

static void test_plain_sgd_by_hand(void)
{
    Network net = make_scalar_net();
    net.layers[0].W.data[0] = 2.0;
    net.layers[0].b[0] = 1.0;
    net.layers[0].dW.data[0] = 4.0;
    net.layers[0].db[0] = -2.0;
    Optimizer opt;
    CHECK(optimizer_init(&opt, &net, &(OptimizerConfig){0.1, 0.0, 0.0}) == NN_OK);
    optimizer_step(&opt, &net, 2);
    CHECK_NEAR(net.layers[0].W.data[0], 1.8, 1e-15);
    CHECK_NEAR(net.layers[0].b[0], 1.1, 1e-15);
    optimizer_free(&opt);
    nn_free(&net);
}

static void test_momentum_by_hand(void)
{
    Network net = make_scalar_net();
    net.layers[0].W.data[0] = 0.0;
    net.layers[0].dW.data[0] = 1.0;
    Optimizer opt;
    CHECK(optimizer_init(&opt, &net, &(OptimizerConfig){0.1, 0.9, 0.0}) == NN_OK);
    const double expected[] = {-0.1, -0.29, -0.561};
    for (int step = 0; step < 3; step++) {
        optimizer_step(&opt, &net, 1);
        CHECK_NEAR(net.layers[0].W.data[0], expected[step], 1e-15);
    }
    optimizer_free(&opt);
    nn_free(&net);
}

static void test_l2_shrinks_weights_not_biases(void)
{
    Network net = make_scalar_net();
    net.layers[0].W.data[0] = 2.0;
    net.layers[0].b[0] = 1.0;
    Optimizer opt;
    CHECK(optimizer_init(&opt, &net, &(OptimizerConfig){0.1, 0.0, 0.5}) == NN_OK);
    optimizer_step(&opt, &net, 1);
    CHECK_NEAR(net.layers[0].W.data[0], 1.9, 1e-15);
    CHECK_NEAR(net.layers[0].b[0], 1.0, 0.0);
    optimizer_free(&opt);
    nn_free(&net);
}

static void test_invalid_configs(void)
{
    const OptimizerConfig bad[] = {
        {0.0, 0.0, 0.0}, {-0.1, 0.0, 0.0}, {NAN, 0.0, 0.0}, {INFINITY, 0.0, 0.0},
        {0.1, 1.0, 0.0}, {0.1, -0.1, 0.0}, {0.1, NAN, 0.0},
        {0.1, 0.0, -1e-4}, {0.1, 0.0, INFINITY}, {0.1, 0.0, NAN},
    };
    Network net = make_scalar_net();
    for (size_t k = 0; k < sizeof bad / sizeof bad[0]; k++) {
        Optimizer opt;
        CHECK(!optimizer_config_is_valid(&bad[k]));
        CHECK(optimizer_init(&opt, &net, &bad[k]) == NN_ERR_INVALID);
        CHECK(opt.velocity == NULL);
    }
    nn_free(&net);
}

static void test_allocation_failure(void)
{
    Network net;
    CHECK(nn_create(&net, (size_t[]){2, 3, 1}, (Activation[]){ACT_TANH, ACT_SIGMOID}, 2, 1u) ==
          NN_OK);
    int failures = 0;
    for (long n = 0; n < 10; n++) {
        Optimizer opt;
        nn_alloc_fail_after(n);
        NnStatus s = optimizer_init(&opt, &net, &(OptimizerConfig){0.1, 0.9, 0.0});
        nn_alloc_fail_after(-1);
        if (s == NN_ERR_ALLOC) {
            failures++;
            CHECK(opt.velocity == NULL && opt.num_layers == 0);
        } else {
            CHECK(s == NN_OK);
        }
        optimizer_free(&opt);
    }
    CHECK(failures == 5);
    nn_free(&net);
}

int main(void)
{
    test_plain_sgd_by_hand();
    test_momentum_by_hand();
    test_l2_shrinks_weights_not_biases();
    test_invalid_configs();
    test_allocation_failure();
    return test_summary("optimizer");
}

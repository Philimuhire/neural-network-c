#include <string.h>

#include "alloc.h"
#include "optimizer.h"
#include "rng.h"
#include "train.h"
#include "test.h"

static Network make_net(const size_t *sizes, const Activation *acts, size_t num_layers,
                        uint64_t seed)
{
    Network net;
    CHECK(nn_create(&net, sizes, acts, num_layers, seed) == NN_OK);
    return net;
}

static Dataset make_xor(void)
{
    Dataset ds;
    CHECK(dataset_init(&ds, 4, 2, 1) == NN_OK);
    const double x[] = {0, 0, 0, 1, 1, 0, 1, 1};
    const double y[] = {0, 1, 1, 0};
    memcpy(ds.inputs, x, sizeof x);
    memcpy(ds.targets, y, sizeof y);
    return ds;
}

static Dataset make_linear_regression(size_t n, uint64_t seed)
{
    Dataset ds;
    CHECK(dataset_init(&ds, n, 2, 1) == NN_OK);
    Rng rng;
    rng_seed(&rng, seed);
    for (size_t i = 0; i < n; i++) {
        double *x = dataset_input(&ds, i);
        x[0] = rng_normal(&rng);
        x[1] = rng_normal(&rng);
        dataset_target(&ds, i)[0] = 3.0 * x[0] - 2.0 * x[1] + 0.5;
    }
    return ds;
}

static Dataset make_three_blobs(size_t n, uint64_t seed)
{
    const double centers[3][2] = {{-2.0, 0.0}, {2.0, 0.0}, {0.0, 2.5}};
    Dataset ds;
    CHECK(dataset_init(&ds, n, 2, 3) == NN_OK);
    Rng rng;
    rng_seed(&rng, seed);
    for (size_t i = 0; i < n; i++) {
        size_t c = i % 3;
        dataset_input(&ds, i)[0] = centers[c][0] + 0.5 * rng_normal(&rng);
        dataset_input(&ds, i)[1] = centers[c][1] + 0.5 * rng_normal(&rng);
        dataset_target(&ds, i)[c] = 1.0;
    }
    return ds;
}

typedef struct {
    size_t calls;
    double previous_loss;
    bool loss_never_rose;
    EpochStats last;
} Recorder;

static void record_epoch(const EpochStats *stats, void *context)
{
    Recorder *r = context;
    if (r->calls > 0 && stats->train_loss > r->previous_loss) {
        r->loss_never_rose = false;
    }
    r->previous_loss = stats->train_loss;
    r->last = *stats;
    r->calls++;
}

static void test_sgd_step_by_hand(void)
{
    Network net = make_net((size_t[]){1, 1}, (Activation[]){ACT_LINEAR}, 1, 1u);
    net.layers[0].W.data[0] = 2.0;
    net.layers[0].b[0] = 1.0;
    net.layers[0].dW.data[0] = 4.0;
    net.layers[0].db[0] = -2.0;
    sgd_step(&net, 0.1, 2);
    CHECK_NEAR(net.layers[0].W.data[0], 1.8, 1e-15);
    CHECK_NEAR(net.layers[0].b[0], 1.1, 1e-15);
    nn_free(&net);
}

static void test_linear_regression_recovers_coefficients(void)
{
    Dataset ds = make_linear_regression(200, 21u);
    Network net = make_net((size_t[]){2, 1}, (Activation[]){ACT_LINEAR}, 1, 2u);
    Recorder rec = {0, 0.0, true, {0}};
    TrainConfig cfg = {500, 200, 0.1, LOSS_MSE, 3u, record_epoch, &rec};

    CHECK(train(&net, &cfg, &ds, NULL) == NN_OK);
    CHECK(rec.calls == 500);
    CHECK(rec.loss_never_rose);
    CHECK(isnan(rec.last.train_accuracy) && isnan(rec.last.val_loss));
    CHECK_NEAR(net.layers[0].W.data[0], 3.0, 1e-6);
    CHECK_NEAR(net.layers[0].W.data[1], -2.0, 1e-6);
    CHECK_NEAR(net.layers[0].b[0], 0.5, 1e-6);
    nn_free(&net);
    dataset_free(&ds);
}

static void test_minibatch_regression_converges(void)
{
    Dataset ds = make_linear_regression(200, 22u);
    Network net = make_net((size_t[]){2, 1}, (Activation[]){ACT_LINEAR}, 1, 4u);
    TrainConfig cfg = {100, 16, 0.05, LOSS_MSE, 5u, NULL, NULL};

    CHECK(train(&net, &cfg, &ds, NULL) == NN_OK);
    CHECK_NEAR(net.layers[0].W.data[0], 3.0, 1e-6);
    CHECK_NEAR(net.layers[0].W.data[1], -2.0, 1e-6);
    CHECK_NEAR(net.layers[0].b[0], 0.5, 1e-6);
    nn_free(&net);
    dataset_free(&ds);
}

static void test_xor_is_learned_for_many_seeds(void)
{
    Dataset ds = make_xor();
    int solved = 0;
    for (uint64_t seed = 1; seed <= 20; seed++) {
        Network net = make_net((size_t[]){2, 4, 1}, (Activation[]){ACT_TANH, ACT_SIGMOID}, 2,
                               seed);
        TrainConfig cfg = {2000, 4, 0.5, LOSS_BCE, seed, NULL, NULL};
        CHECK(train(&net, &cfg, &ds, NULL) == NN_OK);
        double loss, acc;
        CHECK(evaluate(&net, LOSS_BCE, &ds, &loss, &acc) == NN_OK);
        if (acc == 1.0 && loss < 0.05) {
            solved++;
        }
        nn_free(&net);
    }
    printf("  xor solved for %d of 20 seeds\n", solved);
    CHECK(solved == 20);
    dataset_free(&ds);
}

static void test_softmax_classifier_generalizes(void)
{
    Dataset all = make_three_blobs(300, 31u);
    Dataset tr, va;
    CHECK(dataset_split(&all, 0.2, 32u, &tr, &va) == NN_OK);
    Network net = make_net((size_t[]){2, 8, 3}, (Activation[]){ACT_RELU, ACT_SOFTMAX}, 2, 33u);
    Recorder rec = {0, 0.0, true, {0}};
    TrainConfig cfg = {100, 16, 0.1, LOSS_CCE, 34u, record_epoch, &rec};

    CHECK(train(&net, &cfg, &tr, &va) == NN_OK);
    printf("  three blobs: train acc %.3f, val acc %.3f, val loss %.4f\n",
           rec.last.train_accuracy, rec.last.val_accuracy, rec.last.val_loss);
    CHECK(rec.last.val_accuracy >= 0.95);
    nn_free(&net);
    dataset_free(&tr);
    dataset_free(&va);
    dataset_free(&all);
}

static void test_accuracy_counts_thresholded_predictions(void)
{
    Dataset ds = make_xor();
    Network net = make_net((size_t[]){2, 1}, (Activation[]){ACT_SIGMOID}, 1, 1u);
    net.layers[0].W.data[0] = 0.0;
    net.layers[0].W.data[1] = 0.0;
    net.layers[0].b[0] = 5.0;
    double loss, acc;
    CHECK(evaluate(&net, LOSS_BCE, &ds, &loss, &acc) == NN_OK);
    CHECK_NEAR(acc, 0.5, 0.0);
    net.layers[0].b[0] = -5.0;
    CHECK(evaluate(&net, LOSS_BCE, &ds, &loss, &acc) == NN_OK);
    CHECK_NEAR(acc, 0.5, 0.0);
    net.layers[0].W.data[0] = 10.0;
    net.layers[0].W.data[1] = 10.0;
    CHECK(evaluate(&net, LOSS_BCE, &ds, &loss, &acc) == NN_OK);
    CHECK_NEAR(acc, 0.75, 0.0);
    nn_free(&net);
    dataset_free(&ds);
}

static void test_repeated_training_is_identical(void)
{
    Dataset ds = make_three_blobs(60, 41u);
    const size_t sizes[] = {2, 5, 3};
    const Activation acts[] = {ACT_TANH, ACT_SOFTMAX};
    TrainConfig cfg = {20, 7, 0.1, LOSS_CCE, 42u, NULL, NULL};
    Network a = make_net(sizes, acts, 2, 43u);
    Network b = make_net(sizes, acts, 2, 43u);
    CHECK(train(&a, &cfg, &ds, NULL) == NN_OK);
    CHECK(train(&b, &cfg, &ds, NULL) == NN_OK);
    for (size_t l = 0; l < 2; l++) {
        size_t n = a.layers[l].out * a.layers[l].in;
        CHECK(memcmp(a.layers[l].W.data, b.layers[l].W.data, n * sizeof(double)) == 0);
        CHECK(memcmp(a.layers[l].b, b.layers[l].b, a.layers[l].out * sizeof(double)) == 0);
    }
    nn_free(&a);
    nn_free(&b);
    dataset_free(&ds);
}

static void test_last_partial_batch_is_averaged_over_its_size(void)
{
    Dataset ds;
    CHECK(dataset_init(&ds, 3, 1, 1) == NN_OK);
    for (size_t i = 0; i < 3; i++) {
        dataset_input(&ds, i)[0] = 2.0;
        dataset_target(&ds, i)[0] = 1.0;
    }
    const size_t sizes[] = {1, 1};
    const Activation acts[] = {ACT_LINEAR};
    Network trained = make_net(sizes, acts, 1, 61u);
    Network manual = make_net(sizes, acts, 1, 61u);

    TrainConfig cfg = {1, 2, 0.05, LOSS_MSE, 62u, NULL, NULL};
    CHECK(train(&trained, &cfg, &ds, NULL) == NN_OK);

    for (int step = 0; step < 2; step++) {
        nn_zero_grad(&manual);
        nn_forward(&manual, dataset_input(&ds, 0));
        nn_backward(&manual, dataset_input(&ds, 0), dataset_target(&ds, 0), LOSS_MSE);
        sgd_step(&manual, 0.05, 1);
    }
    CHECK_NEAR(trained.layers[0].W.data[0], manual.layers[0].W.data[0], 1e-15);
    CHECK_NEAR(trained.layers[0].b[0], manual.layers[0].b[0], 1e-15);
    nn_free(&trained);
    nn_free(&manual);
    dataset_free(&ds);
}

static void test_shuffle_seed_changes_training_path(void)
{
    Dataset ds = make_three_blobs(30, 71u);
    const size_t sizes[] = {2, 4, 3};
    const Activation acts[] = {ACT_TANH, ACT_SOFTMAX};
    Network a = make_net(sizes, acts, 2, 72u);
    Network b = make_net(sizes, acts, 2, 72u);
    TrainConfig cfg_a = {3, 1, 0.1, LOSS_CCE, 73u, NULL, NULL};
    TrainConfig cfg_b = cfg_a;
    cfg_b.seed = 74u;
    CHECK(train(&a, &cfg_a, &ds, NULL) == NN_OK);
    CHECK(train(&b, &cfg_b, &ds, NULL) == NN_OK);
    CHECK(memcmp(a.layers[0].W.data, b.layers[0].W.data, 8 * sizeof(double)) != 0);
    nn_free(&a);
    nn_free(&b);
    dataset_free(&ds);
}

static void test_invalid_training_setups(void)
{
    Dataset ds = make_xor();
    Network net = make_net((size_t[]){2, 3, 1}, (Activation[]){ACT_TANH, ACT_SIGMOID}, 2, 1u);
    TrainConfig good = {10, 2, 0.1, LOSS_BCE, 1u, NULL, NULL};
    TrainConfig bad;

    bad = good; bad.epochs = 0;
    CHECK(train(&net, &bad, &ds, NULL) == NN_ERR_INVALID);
    bad = good; bad.batch_size = 0;
    CHECK(train(&net, &bad, &ds, NULL) == NN_ERR_INVALID);
    bad = good; bad.learning_rate = 0.0;
    CHECK(train(&net, &bad, &ds, NULL) == NN_ERR_INVALID);
    bad = good; bad.learning_rate = NAN;
    CHECK(train(&net, &bad, &ds, NULL) == NN_ERR_INVALID);
    bad = good; bad.learning_rate = INFINITY;
    CHECK(train(&net, &bad, &ds, NULL) == NN_ERR_INVALID);
    bad = good; bad.loss = LOSS_CCE;
    CHECK(train(&net, &bad, &ds, NULL) == NN_ERR_INVALID);

    Dataset wrong_shape;
    CHECK(dataset_init(&wrong_shape, 4, 3, 1) == NN_OK);
    CHECK(train(&net, &good, &wrong_shape, NULL) == NN_ERR_INVALID);
    CHECK(train(&net, &good, &ds, &wrong_shape) == NN_ERR_INVALID);
    dataset_free(&wrong_shape);

    dataset_input(&ds, 2)[1] = NAN;
    CHECK(train(&net, &good, &ds, NULL) == NN_ERR_INVALID);

    nn_alloc_fail_after(0);
    dataset_input(&ds, 2)[1] = 0.0;
    CHECK(train(&net, &good, &ds, NULL) == NN_ERR_ALLOC);
    nn_alloc_fail_after(-1);

    nn_free(&net);
    dataset_free(&ds);
}

static void test_divergence_is_reported(void)
{
    Dataset ds = make_linear_regression(50, 51u);
    Network net = make_net((size_t[]){2, 1}, (Activation[]){ACT_LINEAR}, 1, 52u);
    Recorder rec = {0, 0.0, true, {0}};
    TrainConfig cfg = {1000, 50, 10.0, LOSS_MSE, 53u, record_epoch, &rec};
    CHECK(train(&net, &cfg, &ds, NULL) == NN_ERR_DIVERGED);
    CHECK(rec.calls < 1000);
    printf("  lr=10 diverged after %zu epochs\n", rec.calls);
    nn_free(&net);
    dataset_free(&ds);
}

int main(void)
{
    test_sgd_step_by_hand();
    test_linear_regression_recovers_coefficients();
    test_minibatch_regression_converges();
    test_xor_is_learned_for_many_seeds();
    test_softmax_classifier_generalizes();
    test_accuracy_counts_thresholded_predictions();
    test_repeated_training_is_identical();
    test_last_partial_batch_is_averaged_over_its_size();
    test_shuffle_seed_changes_training_path();
    test_invalid_training_setups();
    test_divergence_is_reported();
    return test_summary("train");
}

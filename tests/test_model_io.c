#include <stdlib.h>
#include <string.h>

#include "alloc.h"
#include "model_io.h"
#include "rng.h"
#include "test.h"

#define TMP_PATH "build/model_test.txt"

static const char *const VALID =
    "NNC 1\n"
    "loss bce\n"
    "layers 1\n"
    "input 2\n"
    "layer 1 sigmoid\n"
    "weights 0\n"
    "0.5 -0.25\n"
    "biases 0\n"
    "0.125\n"
    "end\n";

static void write_file(const char *contents, size_t len)
{
    FILE *f = fopen(TMP_PATH, "wb");
    CHECK(f != NULL);
    if (f != NULL) {
        fwrite(contents, 1, len, f);
        fclose(f);
    }
}

static NnStatus load_text(const char *contents, Network *net, Loss *loss)
{
    write_file(contents, strlen(contents));
    return model_load(net, loss, TMP_PATH);
}

static void expect_format_error(const char *contents)
{
    Network net;
    Loss loss;
    NnStatus s = load_text(contents, &net, &loss);
    CHECK(s == NN_ERR_FORMAT);
    if (s != NN_ERR_FORMAT) {
        fprintf(stderr, "  accepted:\n%s\n", contents);
    }
    CHECK(net.layers == NULL && net.num_layers == 0);
}

static char *replaced(const char *find, const char *with)
{
    static char buf[1024];
    const char *at = strstr(VALID, find);
    CHECK(at != NULL);
    size_t head = (size_t)(at - VALID);
    snprintf(buf, sizeof buf, "%.*s%s%s", (int)head, VALID, with, at + strlen(find));
    return buf;
}

static void test_minimal_file_loads(void)
{
    Network net;
    Loss loss;
    CHECK(load_text(VALID, &net, &loss) == NN_OK);
    CHECK(loss == LOSS_BCE);
    CHECK(net.num_layers == 1 && net.layers[0].act == ACT_SIGMOID);
    const double *out = nn_forward(&net, (double[]){2.0, 4.0});
    CHECK_NEAR(out[0], 1.0 / (1.0 + exp(-(1.0 - 1.0 + 0.125))), 1e-15);
    nn_free(&net);
}

static void test_round_trip_is_exact(void)
{
    const size_t sizes[] = {3, 7, 5, 4};
    const Activation acts[] = {ACT_RELU, ACT_TANH, ACT_SOFTMAX};
    Network a;
    CHECK(nn_create(&a, sizes, acts, 3, 9u) == NN_OK);
    Rng rng;
    rng_seed(&rng, 10u);
    for (size_t l = 0; l < 3; l++) {
        for (size_t i = 0; i < a.layers[l].out; i++) {
            a.layers[l].b[i] = rng_normal(&rng) / 3.0;
        }
    }
    CHECK(model_save(&a, LOSS_CCE, TMP_PATH) == NN_OK);

    Network b;
    Loss loss;
    CHECK(model_load(&b, &loss, TMP_PATH) == NN_OK);
    CHECK(loss == LOSS_CCE && b.num_layers == 3);
    for (size_t l = 0; l < 3; l++) {
        CHECK(b.layers[l].in == a.layers[l].in && b.layers[l].out == a.layers[l].out);
        CHECK(b.layers[l].act == a.layers[l].act);
        size_t n = a.layers[l].out * a.layers[l].in;
        CHECK(memcmp(a.layers[l].W.data, b.layers[l].W.data, n * sizeof(double)) == 0);
        CHECK(memcmp(a.layers[l].b, b.layers[l].b, a.layers[l].out * sizeof(double)) == 0);
    }
    const double x[] = {0.3, -1.1, 2.4};
    double out_a[4];
    memcpy(out_a, nn_forward(&a, x), sizeof out_a);
    CHECK(memcmp(out_a, nn_forward(&b, x), sizeof out_a) == 0);
    nn_free(&a);
    nn_free(&b);
}

static void test_malformed_files(void)
{
    expect_format_error("");
    expect_format_error(replaced("NNC 1", "NNX 1"));
    expect_format_error(replaced("NNC 1", "NNC 2"));
    expect_format_error(replaced("loss bce", "loss hinge"));
    expect_format_error(replaced("loss bce", "loss cce"));
    expect_format_error(replaced("layers 1", "layers 0"));
    expect_format_error(replaced("layers 1", "layers 2"));
    expect_format_error(replaced("layers 1", "layers 65"));
    expect_format_error(replaced("layers 1", "layers -1"));
    expect_format_error(replaced("input 2", "input 0"));
    expect_format_error(replaced("input 2", "input 70000"));
    expect_format_error(replaced("input 2", "input 2x"));
    expect_format_error(replaced("layer 1 sigmoid", "layer 1 swish"));
    expect_format_error(replaced("layer 1 sigmoid", "layer 1 softmax"));
    expect_format_error(replaced("weights 0", "weights 1"));
    expect_format_error(replaced("0.5 -0.25", "0.5"));
    expect_format_error(replaced("0.5 -0.25", "0.5 -0.25 1.0"));
    expect_format_error(replaced("0.5 -0.25", "0.5 nan"));
    expect_format_error(replaced("0.5 -0.25", "0.5 1e999"));
    expect_format_error(replaced("0.5 -0.25", "0.5 -0.25abc"));
    expect_format_error(replaced("biases 0", "bias 0"));
    expect_format_error(replaced("end\n", ""));
    expect_format_error(replaced("end\n", "end\nextra\n"));
    expect_format_error(replaced("end\n", "end end\n"));
}

static void test_oversized_layers_rejected_before_allocating(void)
{
    expect_format_error("NNC 1\nloss mse\nlayers 1\ninput 65536\nlayer 65536 linear\n");
    expect_format_error("NNC 1\nloss mse\nlayers 2\ninput 2\nlayer 65536 relu\n"
                        "layer 65536 linear\n");
}

static void test_overlong_token_rejected(void)
{
    char buf[512];
    memset(buf, '1', sizeof buf);
    memcpy(buf, "NNC ", 4);
    buf[sizeof buf - 1] = '\0';
    expect_format_error(buf);
}

static void test_every_truncation_is_rejected(void)
{
    const size_t sizes[] = {2, 3, 1};
    const Activation acts[] = {ACT_TANH, ACT_SIGMOID};
    Network net;
    CHECK(nn_create(&net, sizes, acts, 2, 4u) == NN_OK);
    CHECK(model_save(&net, LOSS_BCE, TMP_PATH) == NN_OK);
    nn_free(&net);

    FILE *f = fopen(TMP_PATH, "rb");
    CHECK(f != NULL);
    if (f == NULL) {
        return;
    }
    char full[4096];
    size_t len = fread(full, 1, sizeof full, f);
    fclose(f);
    CHECK(len > 0 && len < sizeof full);

    size_t accepted = 0;
    for (size_t cut = 0; cut < len; cut++) {
        write_file(full, cut);
        Loss loss;
        NnStatus s = model_load(&net, &loss, TMP_PATH);
        if (s == NN_OK) {
            accepted++;
            nn_free(&net);
        } else {
            CHECK(s == NN_ERR_FORMAT);
        }
    }
    CHECK(accepted == 1);
}

static void test_missing_file_and_allocation_failure(void)
{
    Network net;
    Loss loss;
    CHECK(model_load(&net, &loss, "build/no-such-model.txt") == NN_ERR_IO);

    int failures = 0;
    for (long n = 0; n < 12; n++) {
        write_file(VALID, strlen(VALID));
        nn_alloc_fail_after(n);
        NnStatus s = model_load(&net, &loss, TMP_PATH);
        nn_alloc_fail_after(-1);
        if (s == NN_ERR_ALLOC) {
            failures++;
            CHECK(net.layers == NULL);
        } else {
            CHECK(s == NN_OK);
            nn_free(&net);
        }
    }
    CHECK(failures == 8);
}

int main(void)
{
    test_minimal_file_loads();
    test_round_trip_is_exact();
    test_malformed_files();
    test_oversized_layers_rejected_before_allocating();
    test_overlong_token_rejected();
    test_every_truncation_is_rejected();
    test_missing_file_and_allocation_failure();
    remove(TMP_PATH);
    return test_summary("model_io");
}

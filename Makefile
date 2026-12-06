CC     := gcc
CFLAGS := -std=c11 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -Iinclude -g -MMD -MP
LDLIBS := -lm

ifeq ($(SAN),1)
    BUILD   := build/san
    CFLAGS  += -O1 -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all
    LDFLAGS += -fsanitize=address,undefined
else
    BUILD   := build/release
    CFLAGS  += -O2
endif

LIB_SRC := $(filter-out src/main.c,$(wildcard src/*.c))
LIB_OBJ := $(patsubst src/%.c,$(BUILD)/%.o,$(LIB_SRC))
TESTS   := $(patsubst tests/%.c,$(BUILD)/tests/%,$(wildcard tests/test_*.c))
NN      := $(BUILD)/nn
DATAGEN := $(BUILD)/datagen

DATASETS := xor linear moons circles regression spiral

.PHONY: all test sanitize data clean

all: $(NN) $(DATAGEN)

$(BUILD)/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(NN): $(BUILD)/main.o $(LIB_OBJ)
	$(CC) $(LDFLAGS) $^ -o $@ $(LDLIBS)

$(DATAGEN): tools/datagen.c $(BUILD)/rng.o
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(LDFLAGS) $^ -o $@ $(LDLIBS)

$(BUILD)/tests/%: tests/%.c $(LIB_OBJ)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(LDFLAGS) $< $(LIB_OBJ) -o $@ $(LDLIBS)

test: $(TESTS) $(NN) $(DATAGEN)
	@fail=0; for t in $(TESTS); do ./$$t || fail=1; done; \
	sh tests/cli_test.sh $(BUILD) || fail=1; exit $$fail

sanitize:
	$(MAKE) test SAN=1

data: $(DATAGEN)
	@mkdir -p data
	@for d in $(DATASETS); do $(DATAGEN) $$d data/$$d.csv --seed 1 && echo "data/$$d.csv"; done

clean:
	rm -rf build

-include $(LIB_OBJ:.o=.d) $(BUILD)/main.d $(DATAGEN).d $(TESTS:=.d)

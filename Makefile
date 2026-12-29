CC ?= cc
CFLAGS ?= -O3 -shared -fPIC -pthread -Wall -Wextra
EXT_SRC = vendor/claude_quota_frontier/_fast_scan.c
EXT_OUT = vendor/claude_quota_frontier/_fast_scan.so

.PHONY: build-ext test replay clean

$(EXT_OUT): $(EXT_SRC)
	$(CC) $(CFLAGS) $(EXT_SRC) -o $(EXT_OUT).tmp && mv -f $(EXT_OUT).tmp $(EXT_OUT)

build-ext: $(EXT_OUT)

test: build-ext
	python3 -X utf8 -m unittest -v tests.test_shadow tests.test_active

replay: build-ext
	python3 -X utf8 -m cqshadow.econ_replay

clean:
	rm -f $(EXT_OUT) $(EXT_OUT).tmp

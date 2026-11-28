CC ?= cc
CFLAGS ?= -O2 -std=c11

llm_step: llm_step.c
	$(CC) $(CFLAGS) -o $@ $<

# static x86 build for gem5 SE mode (run on Linux)
llm_step_x86: llm_step.c
	x86_64-linux-gnu-gcc -O2 -static -o llm_step $<

clean:
	rm -f llm_step

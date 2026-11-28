CC ?= cc
CFLAGS ?= -O2 -std=c11

llm_step: llm_step.c
	$(CC) $(CFLAGS) -o $@ $<

# static x86 build for gem5 SE mode (on CARC this is done inside the gem5 container by carc/01_build_gem5.slurm)
llm_step_x86: llm_step.c
	gcc -O2 -static -o llm_step_x86 $<

clean:
	rm -f llm_step

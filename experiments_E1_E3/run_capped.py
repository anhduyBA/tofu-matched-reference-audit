"""run.py with a cap on cached GPU memory (4 GB laptop GPU), so Windows does not spill it to RAM. Arithmetic is unchanged."""
import sys, torch
torch.cuda.set_per_process_memory_fraction(0.78)
import run
run.main(sys.argv[1])

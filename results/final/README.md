# Final results

One directory per cluster. Timings are only comparable within one directory:
each holds runs from a single GPU model, recorded in its `node.txt` files.

- `euler/`: UW Euler, NVIDIA RTX 4000 Ada Generation. The ablation at 1024 and
  4096 neurons, profiles and the figures in the main README.

Results from another cluster go in a new sibling directory (for example
`chtc/`) with its own README saying which GPU and which commit it ran.

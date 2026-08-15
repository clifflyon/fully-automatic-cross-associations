# Fully-Automatic Cross Associations

Python implementation of this [paper](https://pdfs.semanticscholar.org/da59/d7d674b6b20f9078b676b262d2a649bf59dc.pdf).

## Getting Started

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/), then run:

```sh
uv run cross-associations NCP
```

[`uv`](https://docs.astral.sh/uv/) creates the virtual environment, installs the
locked dependencies, and runs the project. Replace `NCP` with another bundled
dataset, such as `CP`, `PureZipf`, or `NoisyZipf`. Use `--no-plot` when running
without a graphical display.

See every available dataset and command-line option with:

```sh
uv run cross-associations --help
```

## Testing

```sh
uv run pytest
```

## TODO

- [ ] Handle self-graphs
- [ ] More tests
- [ ] Heuristic initialization
- [X] Test all the data from the paper

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

* I always thought this was an elegant paper.

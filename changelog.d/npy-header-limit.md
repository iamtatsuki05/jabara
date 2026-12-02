### Fixed

- A `.npy` file, or an `.npz` member, whose header is longer than 64 KiB is refused before the header is parsed, and one whose shape has more than 64 dimensions is refused; such a header used to be parsed whole, so a crafted file of a few hundred MB could exhaust memory. `np.load` refuses a header over 10000 characters by default, so no file it reads with its defaults is refused.

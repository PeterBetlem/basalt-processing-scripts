"""Render the accepted S1 figure from deposited-derived Python/HDF5 inputs."""
from pathlib import Path

from s1_hdf5_candidate import RUN, render as render_hdf5

HERE = Path(__file__).resolve().parent


def render(run=RUN):
    return render_hdf5(run=run, output=HERE / 'S1_FINAL_20261110')


if __name__ == '__main__':
    print(render())

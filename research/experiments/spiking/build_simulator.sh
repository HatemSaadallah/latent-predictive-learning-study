#!/usr/bin/env bash
# Builds the authors' spiking simulator on a machine without Boost or root access (the HPC).
# Usage: build_simulator.sh [target folder, default ~/spiking]
# Needs: an MPI C++ compiler (mpicxx), curl, git, and uv for the two Python scripts.
# Result: <target>/lpl/spiking_simulations/sim_lpl_spiking with its rate and connectivity files.
# The commits are the ones named in config.yaml (sources).
set -euo pipefail

target="${1:-$HOME/spiking}"
official_commit=0210f55d72f1
auryn_commit=36b3c197
boost_version=1.74.0
boost_sha256=afff36d392885120bcac079148c177d1f6f7730ec3d47233aa51b0afa4db94a5
boost_name="boost_${boost_version//./_}"
jobs="${BUILD_JOBS:-4}"
# Boost's 60 000 source files unpack slowly on a network file system; BUILD_SCRATCH can point
# to a local disk that allows executing files (the HPC login node's /tmp does not). Only the
# installed libraries go to the target.
scratch="${BUILD_SCRATCH:-$target}"
# The HPC's libmpi refers to a vendor library (hcoll) that its login node does not have;
# without this flag nothing that uses MPI links there.
mpi_link_flags="${MPI_LINK_FLAGS:--Wl,--allow-shlib-undefined}"
mkdir -p "$target" "$scratch"
cd "$target"

if [[ ! -f boost/lib/libboost_mpi.so ]]; then
    (
        cd "$scratch"
        # The HPC's connection truncated this download; if it does, copy the archive into
        # $scratch by hand. The hash check stops a partial file either way.
        if [[ ! -f "$boost_name.tar.gz" ]]; then
            curl -sSL -o "$boost_name.tar.gz" \
                "https://archives.boost.io/release/$boost_version/source/$boost_name.tar.gz"
        fi
        echo "$boost_sha256  $boost_name.tar.gz" | sha256sum --check --quiet -
        if [[ ! -d "$boost_name" ]]; then
            tar -xzf "$boost_name.tar.gz"
        fi
        cd "$boost_name"
        ./bootstrap.sh --prefix="$target/boost" \
            --with-libraries=program_options,serialization,mpi,system,filesystem
        # Boost only recognises a wrapper called mpic++ by itself; Intel MPI has mpicxx.
        echo "using mpi : $(command -v mpicxx) ;" >>project-config.jam
        ./b2 -j"$jobs" -d0 install
    )
fi

if [[ ! -d auryn ]]; then
    git clone --quiet https://github.com/fzenke/auryn.git
fi
git -C auryn checkout --quiet "$auryn_commit"
# Auryn calls MPI's C++ bindings in two error paths; MPI 3 removed them and OpenMPI 5 has
# none. The C call does the same. This is the only change to Auryn's source (plan D-K6).
sed -i 's/MPI::COMM_WORLD.Abort(-1);/MPI_Abort(MPI_COMM_WORLD, -1);/' \
    auryn/src/auryn/SyncBuffer.cpp
if [[ ! -f auryn/build/release/src/libauryn.a ]]; then
    (
        # Auryn's CMake build also wants Boost's date_time and unit-test libraries, for its
        # examples and tests only. The library is compiled directly, with the flags of its
        # CMake release build.
        mkdir -p auryn/build/release/src
        cd auryn/build/release/src
        ls ../../../src/auryn/*.cpp | xargs -P "$jobs" -n 1 \
            mpicxx -O3 -DNDEBUG -march=native -ffast-math -pipe \
            -I"$target/boost/include" -I../../../src -c
        ar rcs libauryn.a ./*.o
    )
fi

if [[ ! -d lpl ]]; then
    git clone --quiet https://github.com/fmi-basel/latent-predictive-learning.git lpl
fi
git -C lpl checkout --quiet "$official_commit"
cd lpl/spiking_simulations
# The authors' Makefile with its paths replaced; the compiler flags are theirs.
include_flags="-I$target/boost/include -I$target/auryn/src -I$target/auryn/dev/src -I.."
optimisation_flags="-O3 -DNDEBUG -ffast-math -funsafe-math-optimizations -march=native -mtune=native"
boost_libraries="-lboost_program_options -lboost_serialization -lboost_mpi -lboost_system -lboost_filesystem"
make sim_lpl_spiking CC=mpicxx AURYNDIR="$target/auryn" \
    CFLAGS="-ansi -Wall -pipe -pedantic $optimisation_flags $include_flags" \
    LDFLAGS="$target/auryn/build/release/src/libauryn.a -L$target/boost/lib $boost_libraries $mpi_link_flags"

# The authors' scripts, unchanged. seaborn is only imported for their plots. The connectivity
# script has no seed of its own, so one is set here (plan D-K5).
export MPLBACKEND=Agg
uv run --no-project --with numpy --with scipy --with matplotlib --with seaborn python mk_rates.py
uv run --no-project --with numpy --with scipy --with matplotlib python -c \
    "import numpy; numpy.random.seed(0); exec(open('mk_local_inh_connectivity.py').read())"
mv local_inh_connectivity.wmat.mtx local_inh_connectivity.wmat
ls -l sim_lpl_spiking rates*.dat local_inh_connectivity.wmat

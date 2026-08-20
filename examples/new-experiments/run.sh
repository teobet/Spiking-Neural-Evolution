#!/bin/bash

cd 1.8\ fitti
julia Evolution\ parameters\ grid\ search.jl >> out.txt

cd ../1.7\ trying\ 2\ output\ parity\ and\ negation\ n=5
julia Evolution\ parameters\ grid\ search.jl >> out.txt

cd ../2.2\ trying\ 2\ output\ parity\ and\ negation\ n=8
julia Evolution\ parameters\ grid\ search.jl >> out.txt

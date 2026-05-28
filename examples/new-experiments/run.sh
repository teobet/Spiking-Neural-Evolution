#!/bin/bash

cd 2.1\ fitting\ parity\ n=8
julia 2.1\ fitting\ parity\ n=8/Evolution\ parameters\ grid\ search.jl >> 2.1\ fitting\ parity\ n=8/Evolution\ parameters\ grid\ search.out

cd ../1.7\ trying\ 2\ output\ parity\ and\ negation\ n=5
julia 1.7\ trying\ 2\ output\ parity\ and\ negation\ n=5/Evolution\ parameters\ grid\ search.jl >> 1.7\ trying\ 2\ output\ parity\ and\ negation\ n=5/Evolution\ parameters\ grid\ search.out

cd ../2.2\ trying\ 2\ output\ parity\ and\ negation\ n=8
julia 2.2\ trying\ 2\ output\ parity\ and\ negation\ n=8/Evolution\ parameters\ grid\ search.jl >> 2.2\ trying\ 2\ output\ parity\ and\ negation\ n=8/Evolution\ parameters\ grid\ search.out

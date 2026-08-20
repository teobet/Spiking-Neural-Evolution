#!/bin/bash

cd 1.9\ fitting\ anf\ complete\ f1
julia Evolution\ parameters\ grid\ search.jl >> out.txt
cd ..

cd 1.10\ fitting\ anf\ partial\ f2
julia Evolution\ parameters\ grid\ search.jl >> out.txt
cd ..

cd 1.11\ fitting\ anf\ complete\ f2
julia Evolution\ parameters\ grid\ search.jl >> out.txt
cd ..

#--------------------------------------------------------------

cd 2.1\ baseline\ study\ excluding\ mutation\ parity\ n=5
julia Evolution\ parameters\ grid\ search.jl >> out.txt
cd ..

cd 2.2\ baseline\ study\ excluding\ crossover\ parity\ n=5
julia Evolution\ parameters\ grid\ search.jl >> out.txt
cd ..

#--------------------------------------------------------------

cd 4.0\ new\ model\ random\ search\ for\ mutation\ probabilites
julia Initial\ values\ for\ Evolution\ Probabilities.jl >> out.txt
cp out.txt ../4.1\ new\ model\ iterations\ increase\ to\ 1000/4.0\ digest.txt
cd ..

cd 4.1\ new\ model\ iterations\ increase\ to\ 1000
julia Iteration\ test.jl >> out.txt
cp out.txt ../4.2\ new\ model\ first\ round\ of\ fine\ grain\ tuning/4.1\ digest.txt
cd ..

cd 4.2\ new\ model\ first\ round\ of\ fine\ grain\ tuning
julia Fine\ tuning\ with\ random\ search.jl >> out.txt
cp out.txt ../4.3\ new\ model\ second\ round\ of\ fine\ grain\ tuning/4.2\ digest.txt
cd ..

cd 4.3\ new\ model\ second\ round\ of\ fine\ grain\ tuning
julia Fine\ tuning\ with\ random\ search.jl >> out.txt
cp out.txt ../4.4\ new\ model\ third\ round\ of\ fine\ grain\ tuning/4.3\ digest.txt
cd ..

cd 4.4\ new\ model\ third\ round\ of\ fine\ grain\ tuning
julia Fine\ tuning\ with\ random\ search.jl >> out.txt
cp out.txt ../4.5\ new\ model\ performance\ with\ reduced\ iterations/4.4\ digest.txt
cd ..

cd 4.5\ new\ model\ performance\ with\ reduced\ iterations
julia Iteration\ test.jl >> out.txt
cd ..

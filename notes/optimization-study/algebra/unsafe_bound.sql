SELECT count(*),sum(x),sum(x*x),sum(z),sum(x*z),sum(z*z),sum(y),sum(x*y),sum(z*y),sum(y*y) FROM d WHERE x IS NOT NULL AND NOT isnan(x) AND z IS NOT NULL AND NOT isnan(z)

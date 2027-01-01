#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Performance (why?)])
#metadata((title: "Performance (why?)")) <website-metadata>

#title()

Imagine 100,000 students at 100 schools. A matrix $X$ with one column per school has 10 million entries. Each row has a single 1 and 99 zeros. XtX can store just one school code per student.

*Skip the zeros.* To total test scores $y$ by school ($X^top y$), XtX adds each score directly to the right school. To find the variance of a school’s column, it just needs the counts of zeros and ones.

*Compute only what you need.* For prediction standard errors, you need one variance per student. #link("recipes/prediction.html")[`quadratic_diagonal()`] computes those 100,000 values directly, skipping a covariance matrix with 10 billion entries.

*Reuse work.* In an iterative fit, #link("fused-operations.html")[`design_prepare()`] plans a calculation once and runs it with new coefficients at each step. Several results can share one pass over the rows.

*Move less data.* XtX works on dense columns in small blocks that fit in fast memory. Several threads can process different blocks at once. For #link("out-of-core.html")[database tables], supported calculations run in the database and only the results travel back.

*When is the gain smaller?* For small tasks, setup can dominate. With a dense matrix already in memory, base R or NumPy may be faster. On the #link("explorer/index.html")[Performance] page, switch from *Build + Run* to *Run* to see how much preparation matters.

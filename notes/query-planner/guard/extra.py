from workloads import run

cases = dict(
    derived_nan='D.T@(bad-D@b),D.sum(),xt.gram_diagonal(D,weights=w)',
    derived_extreme='D.T@(big-D@b),D.sum(),xt.gram_diagonal(D,weights=w)',
    integer_nan='I.T@bad,I.sum(),xt.gram_diagonal(I,weights=w)',
    two_vectors='D.T@y,D.T@z',
    product_and_rhs='D@b,D.T@y',
    row_program='D.T@(w*e),np.sum(e*e)',
    full_and_diag='A,np.diag(A)',
    many_partial='D.T@Y,'+','.join(f'D.T@(y+{j}.)' for j in range(48)),
)
run(cases)

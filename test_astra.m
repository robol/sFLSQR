addpath ~/Software/astra/share/astra/matlab/algorithms/
addpath ~/Software/astra/share/astra/matlab/tools/
addpath ~/Software/astra/share/astra/matlab/mex/

% Size of the image
n = 256;

% Size of the sinogram (nl x na)
nl = 384; na = 180;

% Use CUDA?
cuda = false;

[A, b, xex, release_memory] = create_astra_problem(n, nl, na, cuda);

nit = 150;
rktrunc = 60;
s = 2 * nit + 1;
truncV = @(obj) truncfcn(obj, [n n], rktrunc);
truncU = @(obj) obj; % @(obj) tU(obj, rktrunc);
x0 = lr(zeros(n, 0), zeros(n, 0));
[S1, S2] = create_khatri_sketch(x0, s);
S = @(obj) apply_khatri_sketch(S1, S2, obj);

[x_sFLSQR, ~, ~, Err_sFLSQR, Res_sFLSQR] = ...
    sFLSQR(A, b, S, s, truncV, truncU, xex, ...
    'normal_equations', true, 'nystrom_solution', false, 'maxit', nit);

release_memory();

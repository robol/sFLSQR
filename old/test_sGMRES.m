n = 65;
A = diag(ones(n,1)*2) + diag(ones(n-1,1)*-1,1) + diag(ones(n-1,1)*-1,-1);


E = ones(n,1); F=ones(n,1);
% E = rand(n, 1); F = rand(n, 1);

% Generate the RHS from the solution
X1 = randn(n, 10); X2 = randn(n, 10);
N1 = randn(n, 1); N2 = randn(n, 1);
N1 = N1 / norm(N1, 'fro'); N2 = N2 / norm(N2, 'fro');
% E = [ A*X1, C*X1, N1 ]; F = [ B*X2, D*X2, 1e3 * N2 ];
% Solo per check: X = X1 * X2'; norm(A*X*B' + C*X*D' - E*F')

L = @(obj) lr([A*obj.U, obj.U], [obj.V, A*obj.V]);



%% TEST PART


% Solving AXB' + CXD' = EF'
size(kron(A, eye(n)) + kron(eye(n), A))
size(reshape(E*F', [size(E,1)*size(F,1),1]))
xex = (kron(A, eye(n)) + kron(eye(n), A))\reshape(E*F', [size(E,1)*size(F,1),1]);
xex = reshape(xex, [size(A,2),size(A,2)]);
%% Test algorithms
close all
ktrunc = 1;
b = lr(E, F);
s = 200;

[S1, S2] = create_khatri_sketch(b, s);
S = @(obj) apply_khatri_sketch(S1, S2, obj);
maxit = 100;
rktrunc = 40;
truncV = @(obj) tV(obj, rktrunc);
nystrom_rank = 20;
nystrom_oversampling = 15;
tic
[x, Z, y, Err_sGMRES, Res_sGMRES] = sGMRES(L, b, S, s, truncV, xex, 'maxit', ...
                        maxit, 'ktrunc', ktrunc, 'nystrom_solution', true, ...
                        'nystrom_rank', nystrom_rank, ...
                        'nystrom_oversampling', nystrom_oversampling);
t_nys = toc
figure
plot(Err_sGMRES)
title('Nystrom recovery - error')
figure
plot(Res_sGMRES);
title('Nystrom recovery - residual');

tic
[x, Z, y, Err_sFLSQR, Res_sGMRES] = sGMRES(L, b, S, s, truncV, xex, 'maxit', ...
                        maxit, 'ktrunc', ktrunc, 'nystrom_solution', false, ...
                        'nystrom_rank', nystrom_rank, ...
                        'nystrom_oversampling', nystrom_oversampling);
t_cla = toc
figure
plot(Err_sFLSQR)
title('Classic recovery - error');
figure
plot(Res_sGMRES);
title('Classic recovery - residual');

%Da capire perché il residuo sketchato non è decrescente

% Solving AXB' + CXD' = EF'

matrix_equation_1

xex = (kron(A, B) + kron(C, D))\reshape(E*F', [size(E,1)*size(F,1),1]);
xex = reshape(xex, [size(A,2),size(B,2)]);
%% a
close all
ktrunc = 1;
b = lr(E, F);
s = 1000;
[S1, S2] = create_khatri_sketch(b, s);
S = @(obj) apply_khatri_sketch(S1, S2, obj);
maxit = 50;
rktrunc = 20;
truncV = @(obj) tV(obj, rktrunc);
truncU = @(obj) tU(obj, rktrunc);
nystrom_rank = 25;
nystrom_oversampling = 15;
tic
[x, Z, y, Err_sFLSQR] = sFLSQR(L, LT, b, S, s, truncV, truncU, xex, 'maxit', ...
                        maxit, 'ktrunc', ktrunc, 'nystrom_solution', true, ...
                        'nystrom_rank', nystrom_rank, ...
                        'nystrom_oversampling', nystrom_oversampling);
figure
plot(Err_sFLSQR)
[x, Z, y, Err_sFLSQR] = sFLSQR(L, LT, b, S, s, truncV, truncU, xex, 'maxit', ...
                        maxit, 'ktrunc', ktrunc, 'nystrom_solution', false, ...
                        'nystrom_rank', nystrom_rank, ...
                        'nystrom_oversampling', nystrom_oversampling);
toc
figure
plot(Err_sFLSQR)

%Da capire perché il residuo sketchato non è decrescente
% Solving AXB' + CXD' = EF'

matrix_equation_1

xex = (kron(A, B) + kron(C, D))\reshape(E*F', [size(E,1)*size(F,1),1]);
xex = reshape(xex, [size(A,2),size(B,2)]);
%% Test algorithms
close all
ktrunc = 1;
b = lr(E, F);
s = 50;
normal_equations = true;

if normal_equations
    [S1, S2] = create_khatri_sketch(LT(b), s);
else
    [S1, S2] = create_khatri_sketch(b, s);
end
S = @(obj) apply_khatri_sketch(S1, S2, obj);
maxit = 40;
rktrunc = 30;
truncV = @(obj) tV(obj, rktrunc);
truncU = @(obj) tU(obj, rktrunc);
nystrom_rank = 20;
nystrom_oversampling = 15;
tic
[x, Z, y, Err_sFLSQR, Res_sFLSQR] = sFLSQR(L, LT, b, S, s, truncV, truncU, xex, 'maxit', ...
                        maxit, 'ktrunc', ktrunc, 'nystrom_solution', true, ...
                        'nystrom_rank', nystrom_rank, ...
                        'normal_equations', normal_equations, ...
                        'nystrom_oversampling', nystrom_oversampling);
t_nys = toc
figure
plot(Err_sFLSQR)
title('Nystrom recovery - error')
figure
plot(Res_sFLSQR);
title('Nystrom recovery - residual');

tic
[x, Z, y, Err_sFLSQR, Res_sFLSQR] = sFLSQR(L, LT, b, S, s, truncV, truncU, xex, 'maxit', ...
                        maxit, 'ktrunc', ktrunc, 'nystrom_solution', false, ...
                        'nystrom_rank', nystrom_rank, ...
                        'normal_equations', normal_equations, ...
                        'nystrom_oversampling', nystrom_oversampling);
t_cla = toc
figure
plot(Err_sFLSQR)
title('Classic recovery - error');
figure
plot(Res_sFLSQR);
title('Classic recovery - residual');

%Da capire perché il residuo sketchato non è decrescente
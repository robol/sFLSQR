clear, clc

%% Generating the test problem

rng(0) % ensure some sort of reproducibility

PSF = psfNSGauss([64, 64], 4, 2, 1.5);
% rescaling the PSF values -- meaningful if we think of the physical
% interpretation of PSF
PSF = PSF/sum(PSF(:));
% generating a blurring problem with this PSF
optblur.PSF = PSF;

n = 256;
[Atemp, btemp, xtemp, ProbInfo] = PRblur(n, optblur);
Kall = kronApprox(Atemp);

% taking as A a Kronecker product matrix 
A1 = Kall.a{1};
B1 = Kall.b{1};

A = @(x, tflag)SeparableBlur(x, A1, B1, tflag);

load('peppers_trunc.mat')

b = A_times_vec(A, X(:));
nl = 1e-2;
bn = PRnoise(b, nl);

figure, subplot(1,2,1), imagesc(X), axis image, axis off, colormap gray
subplot(1,2,2), imagesc(reshape(bn, n, n)), axis image, axis off, colormap gray
% solve via LSQR
opth.RegParam = 0;
opth.NoiseLevel = nl;
opth.NoStop = 'on';
opth.x_true = X(:);
opth.DecompOut = 'on';
nit = 100;
[X_lsqr, info_lsqr] = IRhybrid_lsqr(A, bn, 1:nit, opth);

% LR-FLSQR 
rktrunc = 60;
k = 100; 
x0 = zeros(n^2,1);
[X_flsqr, Rnrm_flsqr, Enrm_flsqr, Zmatr, Vmatr, Umatr, Mmatr, Tmatr] = LR_FLSQR(A, bn, k, x0, rktrunc, rktrunc, X(:));


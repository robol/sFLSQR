m = 256;
[A, b, x] = PRblur(m);
%E = eye(m^2);
%Amat = zeros(m^2);
%for i = 1:m^2
%    Amat(:, i) = A*E(:,i);
%end
%b = Amat*x;
nl = 1e-2;
bn = PRnoise(b, nl);
figure, imshow(reshape(x, m,m), []); title('sLR-FLSQR');

opth.RegParam = 0;
opth.NoiseLevel = nl;
opth.NoStop = 'on';
opth.x_true = x;
opth.DecompOut = 'on';
%------------------
% % standard LSQR
nit = 200;
[X_lsqr, info_lsqr] = IRhybrid_lsqr(A, bn, 1:nit, opth);


%------------------
% LR-FLSQR
rktrunc = 30; % rktrunc = 80;
k = 200; x0 = zeros(m^2,1); % eta=1.01; 
[X_flsqr, Rnrm_flsqr, Enrm_flsqr, Zmatr, Vmatr, Umatr, Mmatr, Tmatr] = LR_FLSQR(A, bn, k, x0, rktrunc, rktrunc,x);

%----------------------
rktrunc = 40; % rktrunc = 80;
maxit = 200; % eta=1.01; 
ktrunc = 2;
nV = m;
mU = m;
s = floor(3*maxit);
Sketch = randn(s, m^2)/sqrt(s);
Atimesvec = @(v) A_times_vec(A,v);
Atransptimesvec = @(v) Atransp_times_vec(A, v);
S = @(M) Sketch*M;
tV = @(vin) truncfcn(vin, nV, rktrunc);
%tU = @(vin) rectangular_truncfcn(vin, 65, 421, rktrunc);
%tU = @(vin) vin;  %no truncation involved in U;
tU = @(vin) truncfcn(vin, nV, rktrunc);
[X_sFLSQR, Z, y, Err_sFLSQR] = sFLSQR(Atimesvec, Atransptimesvec, ktrunc, bn, S, s, tV, tU, maxit, x);
%---------------------------
% PLOT

figure, semilogy(info_lsqr.Enrm)
hold on
semilogy(Enrm_flsqr)
semilogy(Err_sFLSQR)
legend('LSQR','LR-FLSQR', 'sFLSQR')

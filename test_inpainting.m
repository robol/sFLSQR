clear, clc

%% Generation of the test problem
%
% Expected: creation of:
%  - A(x)  implementing the forward operator
%  - AT(x) implementing the transpose operator
%  - b     RHS
%  - xex   Exact solution (if available)

load('housetrunc')

n = size(X, 1);
N = n^2;

% first generate the blurring operator
optbl = PRblurshake('defaults');
optbl = PRset(optbl, 'trueImage', X, 'CommitCrime', 'on', 'BlurLevel', 'mild');
[A1, b1, x, ProbInfo] = PRblurshake(optbl);
% then generate the undersampling operator
%Undersampling ratio
p = 0.6; % p = 0.4; % p = 0.3; % p=0.5;
rng(0)
%Mask
% mask = rand(n) < p; 
% ind = find(mask==1);
% M = numel(ind);
% %Mask matrix (sparse matrix in matlab)
% S = sparse(1:M, ind, ones(M, 1), M, N);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% if we want more stuctured patches %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
masktemp = rand(n);
mask = zeros(n); mask(masktemp<p) = 1;
window = zeros(21); hsw = 2; window(11-hsw:11+hsw, 11-hsw:11+hsw) = 1/(hsw+1)^2;
mask1 = conv2(mask,window); hmask = 1.7; mask1 = mask1(11:(size(mask1,1)-10),11:(size(mask1,2)-10)); mask1(mask1<=hmask) = 0; mask1(mask1>hmask) = 1;
ind = find(mask1==1);
M = numel(ind);
%Mask matrix (sparse matrix in matlab)
S = sparse(1:M, ind, ones(M, 1), M, N);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% finally generate the blur-inpaint operator
A = @(xx, tflag) OPblurinpaint(xx, A1, S, tflag);

% generate data
b = A_times_vec(A, x);
bdisp = zeros(N,1); bdisp(ind) = b;
undersampling = nnz(bdisp)/N;
nl = 1e-3; % nl = 0; % 
bn = PRnoise(b, nl);

%% Solution with IR-tools
opth.RegParam = 0;
opth.NoiseLevel = nl;
opth.NoStop = 'on';
opth.x_true = x;
opth.DecompOut = 'on';

% standard LSQR
nit = 150;
[X_lsqr, info_lsqr] = IRhybrid_lsqr(A, bn, 1:nit, opth);

%% Solution with the sFLSQR
rktrunc = 60;
s = 2 * nit + 1;
truncV = @(obj) tV(obj, rktrunc);
truncU = @(obj) obj; % @(obj) tU(obj, rktrunc);
x0 = lr(zeros(n, 0), zeros(n, 0));
[S1, S2] = create_khatri_sketch(x0, s);
S = @(obj) apply_khatri_sketch(S1, S2, obj);

[x_sFLSQR, ~, ~, Err_sFLSQR, Res_sFLSQR] = ...
    sFLSQR(@(x,t) A_wrapper(x,t,A,n), bn, S, s, truncV, truncU, X, ...
    'normal_equations', true, 'nystrom_solution', false, 'maxit', nit);

[x_sFLSQR_memory_free, ~, ~, Err_sFLSQR_memory_free, Res_sFLSQR_memory_free] = ...
    sFLSQR(@(x,t) A_wrapper(x,t,A,n), bn, S, s, truncV, truncU, X, ...
    'normal_equations', true, 'nystrom_solution', false, 'maxit', nit, ...
    'memory_free', true);


% LR-FLSQR 
% rktrunc = 30; % rktrunc = 80;
k = nit; x0 = zeros(N,1); % eta=1.01; 
[X_flsqr, Rnrm_flsqr, Enrm_flsqr, Zmatr, Vmatr, Umatr, Mmatr, Tmatr] = LR_FLSQR(A, bn, k, x0, rktrunc, rktrunc,x);
% 
% % sLR-FLSQR
% rktrunc = 20; % rktrunc = 80;
% k = 100; x0 = zeros(N,1); % eta=1.01; 
% [sX_flsqr, sRnrm_flsqr, sEnrm_flsqr, sZmatr, sVmatr, sUmatr, sMmatr, sTmatr] = sLR_FLSQR(A, b, k, x0, rktrunc, rktrunc,x);

%%%% displaying the results
figure, semilogy(info_lsqr.Enrm)
hold on
semilogy(Err_sFLSQR)
semilogy(Err_sFLSQR_memory_free)
semilogy(Enrm_flsqr)
legend('LSQR', 'sLR-FLSQR', 'sLR-FLSQR-MEMORY-FREE', 'LR-FLSQR')
 
% % X_lsqr_end = reshape(info_lsqr.BestReg.X, n, n);
X_lsqr_end = reshape(X_lsqr(:,end), n, n);
% X_lsqr_cut = X_lsqr_end(105:105+63,124:124+63);
% X_lsqr_cut = imresize(X_lsqr_cut, 4, 'nearest');
figure, imshow(X_lsqr_end, []); title('LSQR');
% figure, imshow(X_lsqr_cut, []);
%X_flsqr_end = reshape(X_flsqr(:,end), n, n);
% X_flsqr_cut = X_flsqr_end(105:105+63,124:124+63);
% X_flsqr_cut = imresize(X_flsqr_cut, 4, 'nearest');
%figure, imshow(X_flsqr_end, []); title('LR-FLSQR');
% figure, imshow(X_flsqr_cut, []);
% X_fnnr5_end = reshape(X_flsqrnnr5(:,end), n, n);
% X_fnnr5_cut = X_fnnr5_end(105:105+63,124:124+63);
% X_fnnr5_cut = imresize(X_fnnr5_cut, 4, 'nearest');
% figure, imshow(X_fnnr5_end, []);
% figure, imshow(X_fnnr5_cut, []);
figure, imshow(full(x_sFLSQR), []); title('sLR-FLSQR');
figure, imshow(full(x_sFLSQR_memory_free), []); title('sLR-FLSQR-MEMORY-FREE');
B = reshape(bdisp, n, n);
% B_cut = B(105:105+63,124:124+63);
% B_cut = imresize(B_cut, 4, 'nearest');
figure, imshow(B, []);
% figure, imshow(B_cut, []);
figure, imshow(reshape(x, n, n), []); title('Original image');

function x = A_wrapper(x, tflag, A, n)

    if strcmp(tflag, 'transp')
        x = Atransp_times_vec(A, x);
        x = lr(reshape(x, n, n), eye(n));
    else
        xx = full(x); xx = xx(:);
        x = A_times_vec(A, xx);
    end
end
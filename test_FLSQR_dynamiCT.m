% generate the test problem

nx = 128;
nt = 38;

[A, b, AA, B, nx, ny, nt, delta, deltaOBO, x_true] = generate_PAT(nx, nx, nt, 1);

x_true_mat = zeros(nx^2,nt);
for i = 1:nt
    x_true_mat(:,i) = reshape(x_true(:,:,i), nx^2, 1);
end
[UX, SX, VX] = svd(x_true_mat, 0);
figure, semilogy(diag(SX)/SX(1,1), 'o'), title('SV X')

x_true_vec = x_true(:);

nl = norm(A*x_true_vec - b)/norm(b);

% solve with LSQR
opth.RegParam = 0;
opth.NoiseLevel = nl;
opth.NoStop = 'on';
opth.x_true = x_true_vec;
opth.DecompOut = 'on';
% % standard LSQR
nit = 30; % nit = 100; % 
[X_lsqr, info_lsqr] = IRhybrid_lsqr(A, b, 1:nit, opth);

% solve with LR-FLSQR 
rktrunc = 5; % rktrunc = 80;
k = 30; x0 = zeros(size(x_true_vec)); % eta=1.01; 
[X_flsqr, Rnrm_flsqr, Enrm_flsqr, Zmatr, Vmatr, Umatr, Mmatr, Tmatr] = LR_FLSQR_reshape(A, b, k, x0, rktrunc, rktrunc, size(x_true_mat), x_true_vec);

%% displaying the results
figure, subplot(3,4,1), imagesc(reshape(x_true_mat(:,1), 128, 128)), axis image, axis off, title('i=1; exact')
subplot(3,4,2), imagesc(reshape(x_true_mat(:,10), 128, 128)), axis image, axis off, title('i=10; exact')
subplot(3,4,3), imagesc(reshape(x_true_mat(:,12), 128, 128)), axis image, axis off, title('i=12; exact')
subplot(3,4,4), imagesc(reshape(x_true_mat(:,30), 128, 128)), axis image, axis off, title('i=30; exact')
subplot(3,4,5), imagesc(reshape(x_lsqr(:,1), 128, 128)), axis image, axis off, title('i=1; LSQR')
subplot(3,4,6), imagesc(reshape(x_lsqr(:,10), 128, 128)), axis image, axis off, title('i=10; LSQR')
subplot(3,4,7), imagesc(reshape(x_lsqr(:,12), 128, 128)), axis image, axis off, title('i=12; LSQR')
subplot(3,4,8), imagesc(reshape(x_lsqr(:,30), 128, 128)), axis image, axis off, title('i=30; FLSQR')
subplot(3,4,9), imagesc(reshape(x_flsqr(:,1), 128, 128)), axis image, axis off, title('i=1; FLSQR')
subplot(3,4,10), imagesc(reshape(x_flsqr(:,10), 128, 128)), axis image, axis off, title('i=10; FLSQR')
subplot(3,4,11), imagesc(reshape(x_flsqr(:,12), 128, 128)), axis image, axis off, title('i=12; FLSQR')
subplot(3,4,12), imagesc(reshape(x_flsqr(:,30), 128, 128)), axis image, axis off, title('i=30; FLSQR')

% relative error history
figure, semilogy(info_lsqr.Enrm(1:30))
hold on
semilogy(Enrm_flsqr)
function [xapprox, RelRes, RelErr, Zmatr, Vmatr, Umatr, Mmatr, Tmatr] = LR_FLSQR_reshape(A,b,m,x0,truncbasis,truncsol,shape,xex)

% input:
% iftrun - 1 for computing truncated SVD of V and X, 2 for doing singular 
%           value shrinkage (as in SVT)
% tau - shrinkage parameter (as in SVT)
% reg - regularization parameter for hybrid FGMRES; 'discrep' for discrepancy 
%           principle based parameter selection, or other numerical values
% eta, nl - used for discrepancy principle; eta is slightly larger than 1,
%           nl is noise level



N = size(x0,1);
M = size(b,1);
n1 = shape(1);
n2 = shape(2);

xapprox = zeros(N,m);
RelRes = zeros(m,1);
RelErr = zeros(m,1);
nb = norm(b);
nx = norm(xex);

Vmatr = zeros(N,m);
Zmatr = zeros(N,m);
Umatr = zeros(M, m+1);
Mmatr = zeros(m+1,m);
Tmatr = zeros(m+1); 

res = b - A_times_vec(A,x0);
nr = norm(res);

rhs = zeros(m+1,1); % projected right-hand side

u = res;
Umatr(:,1) = u/nr;
rhs(1) = nr;
% Iterate
for k=1:m
    disp(k)
    v = Atransp_times_vec(A, Umatr(:,k)); v = v(:);
    for i = 1:k-1
        Tmatr(i,k)=Vmatr(:,i)'*v;
        v = v - Tmatr(i,k)*Vmatr(:,i);
    end
    Tmatr(k,k) = norm(v);
    v = v / Tmatr(k,k);
    Vmatr(:,k) = v;
    z = v;
    z = truncfcn(z, [n1, n2], truncbasis);
    Zmatr(:,k) = z;
    u = A_times_vec(A, z); u = u(:); 
    for i = 1:k
        Mmatr(i,k) = Umatr(:,i)'*u;
        u = u - Mmatr(i,k)*Umatr(:,i);
    end
    Mmatr(k+1,k) = norm(u);
    u = u / Mmatr(k+1,k);
    Umatr(:,k+1) = u;
    
    rhsk = rhs(1:k+1); % current projected rhs
    
    if abs(Tmatr(k,k)) <= eps || abs(Mmatr(k+1,k)) <= eps
        disp('Flexible Golub-Kahan algorithm breaks down')
        Mmatr = Mmatr(1:k+1,1:k);
        Tmatr = Tmatr(1:k,1:k);
        Zmatr = Zmatr(:,1:k);
        Vmatr = Vmatr(:,1:k);
        Umatr = Umatr(:,1:k+1);
        xapprox = xapprox(:,1:k-1);
        break
    end
    Mk = Mmatr(1:k+1,1:k);
    [Uk, Sk, Vk] = svd(Mk);
    if k==1
        Sk = Sk(1,1);
    else
        Sk = diag(Sk);
    end
    rhskhat = Uk'*rhsk;
    RelRes(k) = abs(rhskhat(k+1))/nb;

    Dk = Sk.^2;
    rhskhat = Sk .* rhskhat(1:k);
    yhat = rhskhat(1:k)./Dk;
    y = Vk * yhat;
    d = Zmatr(:,1:k)*y;
    x = x0 + d;
    x = truncfcn(x, [n1, n2], truncsol);
    xapprox(:,k) = x(:);

    RelErr(k) = norm(x-xex)/nx;
end
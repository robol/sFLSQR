function [Z, y] = sFLSQR(A, AT, x0, b, S, tV, tU, maxit)
%SFLSQR 

V = cell(1, maxit);
U = cell(1, maxit);
Z = cell(1, maxit);
W = cell(1, maxit);

H = zeros(maxit + 1, maxit);
T = zeros(maxit, maxit);

SAZ = zeros(size(S, 1), maxit);

bnorm = norm(b);
U{1} = b / bnorm;
W{1} = tU(U{1});

for i = 1 : maxit
    ATW = AT(W{i});

    % Reorthogonalization
    for j = 1 : i - 1
        T(j,i) = V{j}' * ATW;
        ATW = ATW - V{j} * T(j,i);
    end
    T(i,i) = norm(ATW);
    V{i} = ATW / T(i,i);
    Z{i} = tV(V{i});

    AZ = A(Z{i});
    SAZ(:, i) = S * AZ;
    
    for j = 1 : i
        H(j,i) = U{j}' * AZ;
        AZ = AZ - U{j} * H(j,i);
    end
    H(i+1,i) = norm(AZ);
    U{i+1} = AZ / H(i+1,i);
    W{i+1} = tU(U{i+1});
end

end


function [x, Z, y, Err_sFLSQR, Res_sFLSQR, sRes_sFLSQR] = sFLSQR(A, b, S, s, tV, tU, xex, varargin)
%SFLSQR 

p = inputParser;

addOptional(p, 'tol', 1e-6);
addOptional(p, 'ktrunc', 1);
addOptional(p, 'maxit', 100);
addOptional(p, 'check_residual', true);
addOptional(p, 'nystrom_solution', true);
addOptional(p, 'nystrom_rank', 50);
addOptional(p, 'nystrom_oversampling', 25);
addOptional(p, 'normal_equations', false);
addOptional(p, 'memory_free', false);

parse(p, varargin{:});

nystrom_solution = p.Results.nystrom_solution;
nystrom_rank = p.Results.nystrom_rank;
nystrom_oversampling = p.Results.nystrom_oversampling;
tol_stop = p.Results.tol;
ktrunc = p.Results.ktrunc;
maxit = p.Results.maxit;
check_residual = p.Results.check_residual;
normal_equations = p.Results.normal_equations;
memory_free = p.Results.memory_free;

V = cell(1, maxit);
U = cell(1, maxit);
Z = cell(1, maxit);
W = cell(1, maxit);

H = zeros(maxit + 1, maxit);
T = zeros(maxit, maxit);

Err_sFLSQR = zeros(maxit, 1);
Res_sFLSQR = zeros(maxit, 1);
SAZ = zeros(s, maxit); % s is the size of the sketching

if normal_equations
    Sb = S(A(b, 'transp'));
else
    Sb = S(b);
end

bnorm = norm(b);
U{1} = b / bnorm;
W{1} = tU(U{1});


if nystrom_solution
    ZX = {}; YZ = {}; % sol = ZX (YZX)+ YZ
    ATb = A(b, 'transp');
    X = randn(size(ATb.V, 1), nystrom_rank);
    Y = randn(size(ATb.U, 1), nystrom_rank + nystrom_oversampling);
end

for i = 1 : maxit
    % ATW = AT(W{i});
    ATW = A(W{i}, 'transp');

    %% FIRST PARTIAL ORTHOGONALIZATION
    if ~memory_free
        for j = max(1, i-ktrunc) : i-1
            T(j,i) = dot(V{j}, ATW); % Z{j} instead of V{j}? way cheaper
            ATW = ATW - V{j} * T(j,i);
        end
        T(i,i) = norm(ATW);
        V{i} = ATW / T(i,i);
        Z{i} = tV(V{i});
    end
    if memory_free
        for j = max(1, i-ktrunc) : i-1
            T(j,i) = dot(Z{j}, ATW); 
            ATW = ATW - Z{j} * T(j,i);
        end
        Z{i} = tV(ATW);
        T(i,i) = norm(Z{i});
        Z{i} = Z{i} / T(i,i);
    end
    
    if nystrom_solution
        %[ZX{i}, YZ{i}] = nystorm_contraction(Z{i}, X, Y); %scrivere nystrom_contrations
        ZX{i} = Z{i}.U*(Z{i}.V'*X);
        YZ{i} = (Y'*Z{i}.U)*Z{i}.V';
    end

    % AZ = A(Z{i});
    AZ= A(Z{i}, 'notransp');
    if normal_equations
        SAZ(:, i) = S(A(AZ, 'transp'));
    else
        SAZ(:, i) = S(AZ);
    end     
    y = [ SAZ(:, 1:i) ; 0 * eye(i) ] \ [ Sb ; zeros(i,1) ];
    sRes_sFLSQR(i) = norm(SAZ(:, 1:i) * y - Sb)/norm(Sb);
    %fprintf('res = %e\n', sRes_sFLSQR(i));
    %% CHECK SOLUTION
    if isa(b, 'lr')
        x = lr([],[]);
    else
        x = 0;
    end
    
    if check_residual
        if ~nystrom_solution
            for ii = 1:i
                x = x + Z{ii}*y(ii);
                % need truncation but probably leads to numerical
                % cancellation
            end
            Err_sFLSQR(i) = norm(full(x)-xex, 'fro')/norm(xex, 'fro');
        else
            ZXtot = y(1)*ZX{1};
            YZtot = y(1)*YZ{1};
            for ii = 2:i
                ZXtot = ZXtot + y(ii)*ZX{ii};
                YZtot = YZtot + y(ii)*YZ{ii};
            end
            [Q,R] = qr(YZtot*X, 0);
            [Ur,Sr,Vr] = svd(R);
            sr = diag(Sr);
            idx = find(sr/sr(1)>1e-15,1,'last');
            Ur = Ur(:, 1:idx);
            Sr = Sr(1:idx, 1:idx);
            Vr = Vr(:, 1:idx);            
            x = lr(((ZXtot*Vr)/Sr)*Ur', (Q'*YZtot)');
            Err_sFLSQR(i) =norm(full(x)-xex, 'fro')/norm(xex, 'fro');
        end

        Res_sFLSQR(i) = norm(A(x, 'notransp') - b)/norm(b);
        %norm(A(A(x, 'notransp') - b,'transp'))/norm(b)
    end
    %% SECOND PARTIAL ORTHOGONALIZATION
    if ~memory_free
        for j = max(1, i - ktrunc + 1) : i
            H(j,i) = dot(U{j}, AZ); 
            AZ = AZ - U{j} * H(j,i);
        end
        H(i+1,i) = norm(AZ);
        U{i+1} = AZ / H(i+1,i);
        W{i+1} = tU(U{i+1});
    end
    if memory_free
        for j = max(1, i - ktrunc + 1) : i
            H(j,i) = dot(W{j}, AZ); 
            AZ = AZ - W{j} * H(j,i);
        end
        W{i+1} = tU(AZ);
        H(i+1,i) = norm(W{i+1});
        W{i+1} = W{i+1} / H(i+1,i);
    end

end


end

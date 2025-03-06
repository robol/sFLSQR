function [x, Z, y, Err_sGMRES, Res_sGMRES] = sGMRES(A, b, S, s, tV, xex, varargin)
%SFLSQR 

p = inputParser;

addOptional(p, 'tol', 1e-6);
addOptional(p, 'ktrunc', 1);
addOptional(p, 'maxit', 200);
addOptional(p, 'check_residual', true);
addOptional(p, 'nystrom_solution', true);
addOptional(p, 'nystrom_rank', 50);
addOptional(p, 'nystrom_oversampling', 25);


parse(p, varargin{:});

nystrom_solution = p.Results.nystrom_solution;
nystrom_rank = p.Results.nystrom_rank;
nystrom_oversampling = p.Results.nystrom_oversampling;
tol_stop = p.Results.tol;
ktrunc = p.Results.ktrunc;
maxit = p.Results.maxit;
check_residual = p.Results.check_residual;


Z = cell(1, maxit);

H = zeros(maxit + 1, maxit);

Err_sGMRES = zeros(maxit, 1);
Res_sGMRES = zeros(maxit, 1);

SAZ = zeros(s, maxit); % s is the size of the sketching


Sb = S(b);


bnorm = norm(b);
Z{1} = b/bnorm; % we may want to truncate also b;


if nystrom_solution
    ZX = {}; YZ = {}; % sol = ZX (YZX)+ YZ
    X = randn(size(Z{1}.V, 1), nystrom_rank);
    Y = randn(size(Z{1}.U, 1), nystrom_rank + nystrom_oversampling);
    ZX{1} = Z{1}.U*(Z{1}.V'*X);
    YZ{1} = (Y'*Z{1}.U)*Z{1}.V';
end


for i = 1 : maxit
        AZ = A(Z{i});
        SAZ(:, i) = S(AZ);
        for j = max(1, i - ktrunc + 1) : i
            H(j,i) = dot(Z{j}, AZ);
            AZ = AZ - Z{j} * H(j,i);
        end
        AZ = tV(AZ);
        H(i+1,i) = norm(AZ);
        Z{i+1} = AZ / H(i+1,i);        
        y = [ SAZ(:, 1:i) ; 0 * eye(i) ] \ [ Sb ; zeros(i,1) ];
        % fprintf('res = %e\n', norm(SAZ(:, 1:i) * y - Sb));
        %% CHECK SOLUTION
        x = lr([],[]);
    
    if check_residual
        if ~nystrom_solution
            for ii = 1:i
                x = x + Z{ii}*y(ii);
            end
            Err_sGMRES(i) = norm(full(x)-xex)/norm(xex);
        else
            ZXtot = y(1)*ZX{1};
            YZtot = y(1)*YZ{1};
            for ii = 2:i
                ZXtot = ZXtot + y(ii)*ZX{ii};
                YZtot = YZtot + y(ii)*YZ{ii};
            end
            [Q,R] = qr(YZtot*X);
            [Ur,Sr,Vr] = svd(R);
            sr = diag(Sr);
            idx = find(sr/sr(1)>1e-15,1,'last');
            Ur = Ur(:, 1:idx);
            Sr = Sr(1:idx, 1:idx);
            Vr = Vr(:, 1:idx);            
            x = lr(((ZXtot*Vr)/Sr)*Ur', (Q'*YZtot)');
            Err_sGMRES(i) = norm(full(x)-xex)/norm(xex);
            ZX{i+1} = Z{i+1}.U*(Z{i+1}.V'*X);
            YZ{i+1} = (Y'*Z{i+1}.U)*Z{i+1}.V';
        end

        Res_sGMRES(i) = norm(A(x) - b);
    end
end


end

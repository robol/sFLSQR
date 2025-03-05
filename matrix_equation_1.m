%
% Problem from Piccinini, Simoncini, ...
% 
%  AXB' + CXD' = EF'

n = 75; % They use 2001
m = 70; % Could be more, they use 1000, 1200, ..., 1800
A = toeplitz([3,-1,-1/2,zeros(1,n-3)],[3,1,zeros(1,m-2)]);
C = toeplitz([-1, 3, zeros(1, n - 2)], [-1, 1/2, -1, zeros(1, m - 3)]);
% C = toeplitz([-1, 3, zeros(1, n - 2)], [-1, 2, -1, zeros(1, m - 3)]);
D = C;
B = A;

% E = ones(n,1); F=ones(n,1);
% E = rand(n, 1); F = rand(n, 1);

% Generate the RHS from the solution
X1 = randn(m, 10); X2 = randn(m, 10);
N1 = randn(n, 1); N2 = randn(n, 1);
N1 = N1 / norm(N1, 'fro'); N2 = N2 / norm(N2, 'fro');
% E = [ A*X1, C*X1, N1 ]; F = [ B*X2, D*X2, 1e3 * N2 ];
% Solo per check: X = X1 * X2'; norm(A*X*B' + C*X*D' - E*F')

L = @(obj) lr([A*obj.U, C*obj.U], [B*obj.V, D*obj.V]);
LT = @(obj) lr([A'*obj.U, C'*obj.U], [B'*obj.V, D'*obj.V]);



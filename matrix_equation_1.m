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

E = ones(n,1); F=ones(n,1);

L = @(obj) lr([A*obj.U, C*obj.U], [B*obj.V, D*obj.V]);
LT = @(obj) lr([A'*obj.U, C'*obj.U], [B'*obj.V, D'*obj.V]);



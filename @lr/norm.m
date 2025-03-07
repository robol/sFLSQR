function N = norm(obj)
%NORM Summary of this function goes here
%   Detailed explanation goes here
    [~, R1] = qr(obj.U, 0);
    [~, R2] = qr(obj.V, 0);
    N = norm(R1*R2', 'fro');
end


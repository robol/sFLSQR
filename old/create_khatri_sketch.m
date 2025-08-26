function [S1, S2] = create_khatri_sketch(obj, s)
% create a Gaussian sketching of size s x n^2
    n1 = size(obj.U,1);
    n2 = size(obj.V, 1);
    S1 = randn(s, n1)/sqrt(sqrt(s));
    S2 = randn(s, n2)/sqrt(sqrt(s));   
end


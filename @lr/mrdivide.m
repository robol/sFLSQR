function X = mrdivide(obj, A)
%MRDIVIDE obj / A

X = lr(obj.U, A' \ obj.V);

end


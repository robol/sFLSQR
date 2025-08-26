function obj_plus = plus(objX,objY)
%PLUS Summary of this function goes here
%   Detailed explanation goes here
    obj_plus = lr([objX.U, objY.U], [objX.V, objY.V]);
    if size(obj_plus.U, 1) < size(obj_plus.U, 2) | size(obj_plus.V, 1) < size(obj_plus.V, 2)
                if size(obj_plus.U, 1) < size(obj_plus.V, 1)
                    obj_plus = lr(eye(size(U, 1)), obj_plus.V*obj_plus.U');
                else
                    obj_plus = lr(obj_plus.U*obj_plus.V', eye(size(V, 1)));
                end
    end   
end


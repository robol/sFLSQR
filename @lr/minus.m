function obj_minus = minus(objX,objY)
%MINUS Summary of this function goes here
%   Detailed explanation goes here
    obj_minus = lr([objX.U, -objY.U], [objX.V, objY.V]);
    
    if size(obj_minus.U, 1) < size(obj_minus.U, 2) | size(obj_minus.V, 1) < size(obj_minus.V, 2)
                if size(obj_minus.U, 1) < size(obj_minus.V, 1)
                    obj_minus = lr(eye(size(U, 1)), obj_minus.V*obj_minus.U');
                else
                    obj_minus = lr(obj_minus.U*obj_minus.V', eye(size(V, 1)));
                end
    end  
end

function obj_plus = plus(objX,objY)
%PLUS Summary of this function goes here
%   Detailed explanation goes here
    obj_plus = lr([objX.U, objY.U], [objX.V, objY.V]); 
end


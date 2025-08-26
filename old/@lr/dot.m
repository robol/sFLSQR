function inn = dot(objX,objY)
%DOT Summary of this function goes here
%   Detailed explanation goes here
    inn = trace((objX.U'*objY.U)*(objX.V'*objY.V)');
end

